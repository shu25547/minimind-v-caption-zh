#!/usr/bin/env bash
# 项目 A 全流程（按 MiniMind-V 固定版本 1862b633 核对过）。建议第一次逐段复制执行。
# 用法：MM=/root/autodl-tmp/minimind-v RAW="/root/autodl-tmp/raw/*.jsonl" bash run_all.sh
#   MM   ：minimind-v 仓库路径（out/ 里要有官方 sft_vlm_768.pth，model/ 里要有 siglip2-base-p32-256-ve）
#   RAW  ：原始数据（M3IT 格式 jsonl，或 MiniMind-V 格式 parquet，可用通配符）
#          下载见 data/download_m3it.py
#   SIZES：数据规模实验的训练集大小（按描述条数），默认 "700,2000,all"
#   GRPO ：设为 1 才跑第 5 步的强化学习（默认不跑）
set -euo pipefail

MM=${MM:?请设置 MM=minimind-v 仓库路径}
RAW=${RAW:?请设置 RAW=原始数据路径}
SIZES=${SIZES:-700,2000,all}
EPOCHS=${EPOCHS:-3}
BS=${BS:-4}
LR=${LR:-5e-6}
GRPO=${GRPO:-0}
SPLIT_BY_FILE=${SPLIT_BY_FILE:-1}   # 1 = 按文件名用官方 train/val/test 划分（M3IT flickr8k-cn：6000/1000/1000）
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/data/out
mkdir -p "$HERE/results/preds" "$HERE/logs"
cd "$HERE"

train() {  # 用法：train <保存名> <freeze_llm> <训练集 parquet>；权重已存在就跳过（方便中断后接着跑）
  [ -f "$MM/out/$1_768.pth" ] && { echo "已有 $1_768.pth，跳过训练"; return 0; }
  (cd "$MM/trainer" && python train_sft_vlm.py --from_weight sft_vlm --save_weight "$1" --freeze_llm "$2" \
      --data_path "$3" --epochs "$EPOCHS" --batch_size "$BS" --learning_rate "$LR" --max_seq_len 512 \
      --num_workers 4 --log_interval 10 --save_interval 100000) 2>&1 | tee "$HERE/logs/train_$1.log"
}

echo "== 0. 单元测试（指标实现是否正确）"
python tests/test_metrics.py

echo "== 1. 数据准备：按图片切分 train/dev/test，生成数据规模子集"
SPLIT_ARG=""; [ "$SPLIT_BY_FILE" = "1" ] && SPLIT_ARG="--split_by_file"
[ -f "$DATA/test_eval.parquet" ] || python data/prepare_data.py --inputs $RAW --out_dir "$DATA" --train_sizes "$SIZES" $SPLIT_ARG

echo "== 2. 冻结策略消融（训练集 700 条）：2 = 仅投影层 / 1 = 投影层 + 首末层 / 0 = 语言模型全参"
FIRST=${SIZES%%,*}
for F in 2 1 0; do train "cap_f${F}_${FIRST}" "$F" "$DATA/train_${FIRST}.parquet"; done

echo "== 3. 数据规模实验（固定 freeze_llm=1，只改训练数据量）"
for S in ${SIZES//,/ }; do
  [ "$S" = "$FIRST" ] && continue
  train "cap_f1_${S}" 1 "$DATA/train_${S}.parquet"
done

if [ "$GRPO" = "1" ] && [ ! -f "$MM/out/grpo_768.pth" ]; then
  echo "== 4. GRPO：以 CIDEr-D 为奖励，从数据最多的 SFT 权重出发"
  LAST=${SIZES##*,}
  python rl/grpo_caption.py --minimind_dir "$MM" --init_weight "$MM/out/cap_f1_${LAST}_768.pth" \
      --train "$DATA/train_eval.parquet" --dev "$DATA/dev_eval.parquet" \
      --out_weight "$MM/out/grpo_768.pth" --log results/grpo_log.csv --steps 300 2>&1 | tee logs/grpo.log
fi

echo "== 5. 生成描述（贪心解码），开发集和测试集各一份"
NAMES="base"
for F in 2 1 0; do NAMES="$NAMES cap_f${F}_${FIRST}"; done
for S in ${SIZES//,/ }; do [ "$S" = "$FIRST" ] || NAMES="$NAMES cap_f1_${S}"; done
[ "$GRPO" = "1" ] && NAMES="$NAMES grpo"
for SPLIT in dev test; do
  for N in $NAMES; do
    W="$MM/out/${N}_768.pth"; [ "$N" = "base" ] && W="$MM/out/sft_vlm_768.pth"
    [ -f "$W" ] || { echo "跳过 $N（没有权重）"; continue; }
    OUT="results/preds/${SPLIT}_${N}.jsonl"
    [ -f "$OUT" ] || python eval/generate_captions.py --minimind_dir "$MM" --weight_path "$W" \
        --data "$DATA/${SPLIT}_eval.parquet" --out "$OUT"
  done
done

echo "== 6. 打分 + 显著性检验（开发集用来选方案，测试集报最终结果）"
for SPLIT in dev test; do
  P=""
  for N in $NAMES; do [ -f "results/preds/${SPLIT}_${N}.jsonl" ] && P="$P $N=results/preds/${SPLIT}_${N}.jsonl"; done
  HUMAN_ARGS=""
  [ "$SPLIT" = "test" ] && [ -f human_scores.csv ] && HUMAN_ARGS="--human human_scores.csv --human_for cap_f1_${FIRST}"
  python eval/score.py --refs "$DATA/${SPLIT}_eval.parquet" --preds $P --baseline base $HUMAN_ARGS --out_dir "results/$SPLIT"
done

echo "== 7. 网页报告（测试集结果）：先整理数据规模曲线和 GRPO 日志"
python - "$SIZES" <<'PY'
import json, sys
sizes = sys.argv[1].split(",")
m = json.load(open("results/test/metrics.json", encoding="utf-8"))["systems"]
pts = {s: m[f"cap_f1_{s}"]["CIDEr"] for s in sizes if f"cap_f1_{s}" in m}
if len(pts) > 1:
    json.dump(pts, open("results/test/scaling.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("数据规模曲线：", pts)
PY
[ -f results/grpo_log.csv ] && cp results/grpo_log.csv results/test/
python viz/build_report.py --results results/test --test "$DATA/test_eval.parquet"
echo "完成：打开 results/test/report.html"
