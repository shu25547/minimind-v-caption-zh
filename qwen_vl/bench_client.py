"""压测 vLLM 部署的推理服务（OpenAI 兼容接口），同时把生成的描述存下来算分。

先启动服务（见 qwen_vl/README.md 第 5 步），然后：
  python qwen_vl/bench_client.py --data data/out/test_eval.parquet --n 200 --concurrency 8 \
      --model_name qwen_sft --out results/preds/test_qwen_vllm_bf16.jsonl

输出：端到端延迟 P50 / P90、吞吐（张 / 秒），写到同名 .meta.json。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROMPT, load_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_name", default="qwen_sft")
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()

    client = OpenAI(base_url=a.base_url, api_key="EMPTY")
    data = load_eval(a.data)[: a.n]

    def one(item):
        i, b, _ = item
        url = "data:image/jpeg;base64," + base64.b64encode(b).decode()
        t0 = time.time()
        r = client.chat.completions.create(
            model=a.model_name, temperature=0, max_tokens=48,
            messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": PROMPT}]}],
        )
        return i, r.choices[0].message.content.strip().split("\n")[0], time.time() - t0

    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(one, data))
    wall = time.time() - t0
    lat = np.array([x[2] for x in res])
    with open(a.out, "w", encoding="utf-8") as f:
        for i, c, _ in res:
            f.write(json.dumps({"id": i, "caption": c}, ensure_ascii=False) + "\n")
    meta = {"n": len(res), "concurrency": a.concurrency, "latency_p50_s": float(np.percentile(lat, 50)),
            "latency_p90_s": float(np.percentile(lat, 90)), "throughput_img_per_s": len(res) / wall}
    with open(a.out.replace(".jsonl", ".meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
