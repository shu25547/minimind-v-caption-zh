"""把 LoRA 合并回原模型，得到一个普通的 Qwen2.5-VL 权重目录，给 vLLM 部署用。

  python qwen_vl/merge_lora.py --model $QWEN --lora ckpt/qwen_sft_all --out ckpt/qwen_sft_all_merged
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--lora", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, a.lora).merge_and_unload()
model.save_pretrained(a.out, safe_serialization=True)
AutoProcessor.from_pretrained(a.model).save_pretrained(a.out)
print("合并完成：", a.out)
