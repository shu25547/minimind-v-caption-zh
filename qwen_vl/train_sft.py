"""Qwen2.5-VL-3B 中文图像描述 LoRA SFT。

做法（简历上的每一条都在这里）：
- 冻结 ViT 视觉编码器和投影层（merger），只在语言模型的 7 类线性层（q/k/v/o/gate/up/down）上加 LoRA。
  理由：MiniMind-V 实验已经说明「看懂」靠视觉部分、「怎么说」靠语言模型；
  这个任务要改的是说法（简短的中文描述），所以只动语言模型，参数少、不易过拟合。
- 只对助手回答部分算 loss：找到最后一个 "<|im_start|>assistant\n" 的位置，前面全部设成 -100。
- 训练时限制图片的视觉 token 上限（--max_tokens），和评测时保持一致。

用法：
  python qwen_vl/train_sft.py --model /root/autodl-tmp/Qwen2.5-VL-3B-Instruct \
      --data data/out/train_all.parquet --out ckpt/qwen_sft_all
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Trainer, TrainingArguments

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_train, messages, to_pil, tokens_to_pixels  # noqa: E402

# 只匹配语言模型里的线性层；视觉编码器（名字里带 visual）的 MLP 也叫 gate/up/down_proj，要排除
LORA_TARGET = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


class CaptionDS(Dataset):
    def __init__(self, path, limit=0):
        self.rows = load_train(path)
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class Collator:
    def __init__(self, processor):
        self.p = processor
        self.start = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __call__(self, batch):
        texts = [self.p.apply_chat_template(messages(answer=c), tokenize=False, add_generation_prompt=False) for _, c in batch]
        images = [to_pil(b) for b, _ in batch]
        enc = self.p(text=texts, images=images, padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        L = len(self.start)
        for i, ids in enumerate(enc["input_ids"].tolist()):
            pos = -1
            for j in range(len(ids) - L, -1, -1):  # 从后往前找助手回答的起点
                if ids[j : j + L] == self.start:
                    pos = j + L
                    break
            if pos < 0:
                raise ValueError("没找到助手回答的起点，检查 chat template")
            labels[i, :pos] = -100  # 系统提示、图片 token、用户指令都不算 loss
        enc["labels"] = labels
        return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_tokens", type=int, default=256, help="每张图的视觉 token 上限")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="冒烟测试用：只取前 N 条")
    a = ap.parse_args()

    processor = AutoProcessor.from_pretrained(a.model, min_pixels=tokens_to_pixels(4), max_pixels=tokens_to_pixels(a.max_tokens))
    processor.tokenizer.padding_side = "right"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    cfg = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules=LORA_TARGET, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.enable_input_require_grads()  # 梯度检查点 + LoRA 时需要

    ds = CaptionDS(a.data, a.limit)
    print(f"训练样本 {len(ds)} 条")
    # 预热步数自己算（新版 transformers 去掉了 warmup_ratio 参数）：总更新步数的 3%
    total_steps = math.ceil(len(ds) / (a.bs * a.ga)) * a.epochs
    warmup_steps = max(1, int(0.03 * total_steps))
    args = TrainingArguments(
        output_dir=a.out, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.ga,
        learning_rate=a.lr, num_train_epochs=a.epochs, lr_scheduler_type="cosine", warmup_steps=warmup_steps,
        bf16=True, logging_steps=10, save_strategy="no", report_to="none", remove_unused_columns=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=2, seed=42,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=Collator(processor))
    trainer.train()
    model.save_pretrained(a.out)
    processor.save_pretrained(a.out)
    with open(os.path.join(a.out, "log_history.json"), "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, ensure_ascii=False, indent=1)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"保存到 {a.out}；可训练参数 {n_train/1e6:.1f}M / 总参数 {n_all/1e9:.2f}B（{100*n_train/n_all:.2f}%）")


if __name__ == "__main__":
    main()
