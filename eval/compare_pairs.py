"""微调方案之间两两比较（配对 bootstrap），补充 score.py 只和 base 比的结果。

    python eval/compare_pairs.py --split test
    python eval/compare_pairs.py --split dev

读 results/<split>/per_sample.csv，写 results/<split>/pairwise.json。
p 值为双侧：2 * min(P(差 <= 0), P(差 >= 0))，10000 次重采样。
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

PAIRS = [
    # 冻结策略消融（训练集 700 张）
    ("cap_f2_700", "cap_f1_700"),
    ("cap_f1_700", "cap_f0_700"),
    ("cap_f2_700", "cap_f0_700"),
    # 数据规模（freeze_llm=1）
    ("cap_f1_700", "cap_f1_2000"),
    ("cap_f1_2000", "cap_f1_all"),
    ("cap_f1_700", "cap_f1_all"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results_dir", default="results", help="Qwen 部分用 results_qwen")
    ap.add_argument("--pairs", default=None, help="自定义比较对，如 qwen_zs:qwen_sft_all,qwen_sft_700:qwen_sft_all")
    a = ap.parse_args()
    pairs = [tuple(x.split(":")) for x in a.pairs.split(",")] if a.pairs else PAIRS

    path = os.path.join(a.results_dir, a.split, "per_sample.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    scores = {k[: -len("_cider")]: np.array([float(r[k]) for r in rows])
              for k in rows[0] if k.endswith("_cider")}
    n = len(rows)
    idx = np.random.default_rng(a.seed).integers(0, n, size=(a.n_boot, n))

    out = []
    for A, B in pairs:
        if A not in scores or B not in scores:
            continue
        d = scores[B] - scores[A]
        boots = d[idx].mean(axis=1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
        out.append({"A": A, "B": B, "n": n, "mean_diff": float(d.mean()),
                    "ci_low": float(lo), "ci_high": float(hi), "p_two_sided": float(p),
                    "significant": bool(lo > 0 or hi < 0)})
        print(f"{B:>12} - {A:<12} {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p={p:.4f}")

    with open(os.path.join(a.results_dir, a.split, "pairwise.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
