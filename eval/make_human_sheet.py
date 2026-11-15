"""
生成人工评分表（盲评）：打乱顺序、不显示是哪个方案，你在 score 列填 1-5 分。

  python eval/make_human_sheet.py --refs data/out/test_eval.parquet --preds results/preds/freeze1.jsonl --out human_sheet.csv
  # 用 Excel 打开 human_sheet.csv，填完 score 列后另存为 human_scores.csv（保留 id、score 两列即可）

评分标准与 llm_judge.py 的 RUBRIC 完全相同，这样人工分和裁判分才可比。
150 条大约需要 1 小时。建议隔天再打一遍其中 30 条，算自己的前后一致性（重测信度）。
"""
import argparse
import csv
import json
import random

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", default="human_sheet.csv")
    a = ap.parse_args()
    refs = {str(r["id"]): json.loads(r["refs"]) for _, r in pd.read_parquet(a.refs).iterrows()}
    preds = [json.loads(l) for l in open(a.preds, encoding="utf-8") if l.strip()]
    random.Random(0).shuffle(preds)
    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig 让 Excel 正确显示中文
        w = csv.writer(f)
        w.writerow(["id", "参考描述", "待评描述", "score"])
        for p in preds:
            w.writerow([p["id"], " | ".join(refs.get(str(p["id"]), [])), p["caption"], ""])
    print("写出", a.out)


if __name__ == "__main__":
    main()
