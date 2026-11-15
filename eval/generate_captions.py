"""
用某个权重给测试集（或开发集）每张图生成一句描述。

  python eval/generate_captions.py --minimind_dir /root/minimind-v --weight_path /root/minimind-v/out/sft_vlm_768.pth \
      --data data/out/test_eval.parquet --out results/preds/base.jsonl

评测一律用贪心解码（do_sample=False），保证同一个权重跑两次结果一样——这就是"固定生成参数做对照"。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mm_adapter as mm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimind_dir", required=True)
    ap.add_argument("--weight_path", required=True)
    ap.add_argument("--data", default="data/out/test_eval.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--prompt", default=mm.DEFAULT_PROMPT)
    a = ap.parse_args()

    cfg = mm.MMConfig(minimind_dir=a.minimind_dir, weight_path=a.weight_path)
    model, tok, pre = mm.load_model(cfg)
    model.eval()
    df = pd.read_parquet(a.data)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for _, row in tqdm(df.iterrows(), total=len(df)):
            with torch.no_grad():
                cap = mm.caption(model, tok, pre, bytes(row["image_bytes"]), prompt=a.prompt, device=cfg.device,
                                 do_sample=False, max_new_tokens=a.max_new_tokens)
            f.write(json.dumps({"id": row["id"], "caption": cap}, ensure_ascii=False) + "\n")
    print("写出", a.out)


if __name__ == "__main__":
    main()
