"""用 transformers 批量生成描述，并记录视觉 token 数、耗时和显存（视觉 token 消融就靠它）。

  # 零样本
  python qwen_vl/infer.py --model $QWEN --data data/out/test_eval.parquet --out results/preds/test_qwen_zs_t256.jsonl
  # SFT 后（自动合并 LoRA）
  python qwen_vl/infer.py --model $QWEN --lora ckpt/qwen_sft_all --max_tokens 64 \
      --data data/out/test_eval.parquet --out results/preds/test_qwen_sft_all_t64.jsonl

输出：jsonl（id, caption），格式和 MiniMind-V 部分一致，可直接交给 eval/score.py；
另写一个同名的 .meta.json：平均视觉 token 数、每张图平均耗时、峰值显存。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_eval, messages, to_pil, tokens_to_pixels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_tokens", type=int, default=256, help="每张图的视觉 token 上限")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_new", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prompt", default=None, help="换一种提示词（做「只改提示词、不训练」的对照）")
    a = ap.parse_args()

    processor = AutoProcessor.from_pretrained(a.model, min_pixels=tokens_to_pixels(4), max_pixels=tokens_to_pixels(a.max_tokens))
    processor.tokenizer.padding_side = "left"  # 批量生成必须左填充
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    if a.lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.lora).merge_and_unload().eval()
    image_pad = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    data = load_eval(a.data)
    if a.limit:
        data = data[: a.limit]
    prompt = processor.apply_chat_template((messages(prompt=a.prompt) if a.prompt else messages()), tokenize=False, add_generation_prompt=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    n_vis, t_total = [], 0.0
    with open(a.out, "w", encoding="utf-8") as f, torch.no_grad():
        for s in range(0, len(data), a.bs):
            batch = data[s : s + a.bs]
            enc = processor(text=[prompt] * len(batch), images=[to_pil(b) for _, b, _ in batch], padding=True, return_tensors="pt").to("cuda")
            n_vis += (enc["input_ids"] == image_pad).sum(dim=1).tolist()
            torch.cuda.synchronize()
            t0 = time.time()
            out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False)
            torch.cuda.synchronize()
            t_total += time.time() - t0
            caps = processor.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for (i, _, _), c in zip(batch, caps):
                c = c.strip().split("\n")[0].strip()
                f.write(json.dumps({"id": i, "caption": c}, ensure_ascii=False) + "\n")
            print(f"{min(s + a.bs, len(data))}/{len(data)}  例：{caps[0].strip()[:40]}", flush=True)

    meta = {
        "n_images": len(data), "max_tokens": a.max_tokens, "batch_size": a.bs,
        "avg_visual_tokens": sum(n_vis) / max(1, len(n_vis)),
        "sec_per_image": t_total / max(1, len(data)),
        "peak_mem_GB": torch.cuda.max_memory_allocated() / 1024**3,
        "lora": a.lora,
    }
    with open(a.out.replace(".jsonl", ".meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
