"""
给多个方案打分 + 统计检验，结果写到 results/metrics.json 和 results/per_sample.csv。

  python eval/score.py --refs data/out/test_eval.parquet \
      --preds base=results/preds/base.jsonl proj=results/preds/freeze2.jsonl \
              proj_ends=results/preds/freeze1.jsonl full=results/preds/freeze0.jsonl grpo=results/preds/grpo.jsonl \
      --baseline base \
      --human human_scores.csv          # 可选：你之前的人工评分，两列 id,score
      --judge base=results/judge/base.jsonl ...   # 可选：llm_judge.py 的输出

说明：CIDEr 的 IDF 用测试集参考描述建立（与 COCO 官方评测做法一致）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.metrics import CiderD, corpus_bleu, repetition_ratio, sentence_bleu  # noqa: E402
from eval.stats import bootstrap_ci, paired_bootstrap, rank_corr  # noqa: E402


def load_preds(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[str(r["id"])] = r.get("caption", r.get("score"))
    return out


def kv(items):
    return dict(x.split("=", 1) for x in items or [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--preds", nargs="+", required=True, help="名字=路径")
    ap.add_argument("--baseline", default=None, help="和谁比提升，默认第一个")
    ap.add_argument("--human", default=None, help="人工评分 csv：id,score（针对某一个方案的输出）")
    ap.add_argument("--human_for", default=None, help="人工评分对应的是哪个方案，默认 baseline 之后的第一个")
    ap.add_argument("--judge", nargs="*", default=None, help="名字=llm_judge 输出路径")
    ap.add_argument("--tok", default="char", choices=["char", "jieba"])
    ap.add_argument("--out_dir", default="results")
    a = ap.parse_args()

    df = pd.read_parquet(a.refs)
    refs = {str(r["id"]): json.loads(r["refs"]) for _, r in df.iterrows()}
    cider = CiderD(refs.values(), tok=a.tok)
    preds = {k: load_preds(v) for k, v in kv(a.preds).items()}
    names = list(preds)
    base = a.baseline or names[0]

    results, per_sample = {"systems": {}, "vs_baseline": {}, "baseline": base, "n_test": len(refs), "tokenizer": a.tok}, {}
    for name, p in preds.items():
        p = {k: v for k, v in p.items() if k in refs}
        c_mean, c_per = cider.corpus_score(p, {k: refs[k] for k in p})
        b_per = {k: sentence_bleu(p[k], refs[k], a.tok) for k in p}
        _, lo, hi = bootstrap_ci(list(c_per.values()))
        results["systems"][name] = {
            "CIDEr": c_mean,
            "CIDEr_ci": [lo, hi],
            "BLEU4": corpus_bleu(p, {k: refs[k] for k in p}, a.tok),
            "avg_len": sum(len(x) for x in p.values()) / max(1, len(p)),
            "repetition": sum(repetition_ratio(x) for x in p.values()) / max(1, len(p)),
        }
        per_sample[name] = {"cider": c_per, "bleu": b_per, "caption": p}

    for name in names:
        if name != base:
            results["vs_baseline"][name] = paired_bootstrap(per_sample[base]["cider"], per_sample[name]["cider"])

    # 自动指标 vs 人工评分
    if a.human:
        target = a.human_for or next(n for n in names if n != base)
        with open(a.human, encoding="utf-8-sig") as f:  # 兼容 Excel 另存的带 BOM 文件
            human = {str(r["id"]): float(r["score"]) for r in csv.DictReader(f)}
        corr = {
            "CIDEr": rank_corr(per_sample[target]["cider"], human),
            "BLEU4": rank_corr(per_sample[target]["bleu"], human),
        }
        judges = kv(a.judge)
        if target in judges:
            corr["LLM_judge"] = rank_corr({k: float(v) for k, v in load_preds(judges[target]).items()}, human)
        results["human_agreement"] = {"system": target, **corr}

    if a.judge:
        results["judge_mean"] = {}
        for name, path in kv(a.judge).items():
            j = {k: float(v) for k, v in load_preds(path).items()}
            m, lo, hi = bootstrap_ci(list(j.values()))
            results["judge_mean"][name] = {"mean": m, "ci": [lo, hi]}

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    with open(os.path.join(a.out_dir, "per_sample.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "refs"] + [f"{n}_{c}" for n in names for c in ("caption", "cider")])
        for k in refs:
            w.writerow([k, " | ".join(refs[k])] + [x for n in names for x in (per_sample[n]["caption"].get(k, ""), round(per_sample[n]["cider"].get(k, 0), 4))])

    print(f"{'方案':<12}{'CIDEr':>8}{'95%CI':>18}{'BLEU-4':>9}{'长度':>7}")
    for n, r in results["systems"].items():
        print(f"{n:<12}{r['CIDEr']:>8.3f}   [{r['CIDEr_ci'][0]:.3f}, {r['CIDEr_ci'][1]:.3f}]{r['BLEU4']:>9.4f}{r['avg_len']:>7.1f}")
    for n, r in results["vs_baseline"].items():
        flag = "显著" if r["significant"] else "不显著"
        print(f"{n} vs {base}: ΔCIDEr = {r['mean_diff']:+.3f}  95%CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  {flag}")
    if "human_agreement" in results:
        print("与人工评分的相关：", json.dumps(results["human_agreement"], ensure_ascii=False))


if __name__ == "__main__":
    main()
