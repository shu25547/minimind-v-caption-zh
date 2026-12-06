#!/usr/bin/env bash
# Qwen2.5-VL-3B 部分一键流程：零样本 → LoRA SFT（700 / 全量）→ 视觉 token 消融 → 打分 → 两两比较
# 用法：QWEN=/root/autodl-tmp/Qwen2.5-VL-3B-Instruct bash qwen_vl/run_qwen.sh
# 前提：data/out/ 下已有 prepare_data.py 产出的 train_700 / train_all / dev_eval / test_eval parquet
#       （跑过 MiniMind-V 部分就有；没有的话先跑 run_all.sh 的数据准备那一步）
# 已有的预测文件和权重会跳过，中断后可以接着跑。
set -euo pipefail
# 显存小于 24G 时：TRAIN_BS=2 TRAIN_GA=8 INFER_BS=8 QWEN=... bash qwen_vl/run_qwen.sh（等效批大小不变，都是 16）
TRAIN_BS=${TRAIN_BS:-8}; TRAIN_GA=${TRAIN_GA:-2}; INFER_BS=${INFER_BS:-16}
QWEN=${QWEN:?请设置 QWEN=Qwen2.5-VL-3B-Instruct 权重目录}
HERE=$(cd "$(dirname "$0")/.." && pwd); cd "$HERE"
DATA=data/out; P=results/preds; mkdir -p "$P" ckpt logs results_qwen

infer() {  # infer <名字> <split> <视觉token上限> [lora目录]
  local out="$P/$2_$1.jsonl"
  [ -f "$out" ] && { echo "已有 $out，跳过"; return 0; }
  python qwen_vl/infer.py --model "$QWEN" ${4:+--lora "$4"} --max_tokens "$3" --bs "$INFER_BS" \
      --data "$DATA/$2_eval.parquet" --out "$out" 2>&1 | tee "logs/infer_$2_$1.log"
}
train() {  # train <名字> <训练集>
  [ -f "ckpt/$1/adapter_config.json" ] && { echo "已有 ckpt/$1，跳过训练"; return 0; }
  python qwen_vl/train_sft.py --model "$QWEN" --data "$DATA/$2" --out "ckpt/$1" --bs "$TRAIN_BS" --ga "$TRAIN_GA" 2>&1 | tee "logs/train_$1.log"
}

# 1. 零样本基线（视觉 token 上限 256 ≈ 原图分辨率）
infer qwen_zs test 256
# 2. LoRA SFT：700 张（和 MiniMind-V 同数据量对比）与全量
train qwen_sft_700 train_700.parquet
train qwen_sft_all train_all.parquet
infer qwen_sft_700 test 256 ckpt/qwen_sft_700
infer qwen_sft_all test 256 ckpt/qwen_sft_all
# 3. 视觉 token 消融：同一个全量模型，只降低输入分辨率
infer qwen_sft_all_t128 test 128 ckpt/qwen_sft_all
infer qwen_sft_all_t64  test 64  ckpt/qwen_sft_all
# 4. 开发集复核（只跑两个关键方案，检查结论方向是否一致）
infer qwen_zs dev 256
infer qwen_sft_all dev 256 ckpt/qwen_sft_all

# 5. 打分（MiniMind-V 最好的方案也放进来，同一测试集、同一 CIDEr IDF，可直接比较）
MM_BEST=""; [ -f "$P/test_cap_f1_all.jsonl" ] && MM_BEST="minimind_f1_all=$P/test_cap_f1_all.jsonl"
python eval/score.py --refs "$DATA/test_eval.parquet" --baseline qwen_zs --out_dir results_qwen/test --preds \
  qwen_zs=$P/test_qwen_zs.jsonl qwen_sft_700=$P/test_qwen_sft_700.jsonl qwen_sft_all=$P/test_qwen_sft_all.jsonl \
  qwen_sft_all_t128=$P/test_qwen_sft_all_t128.jsonl qwen_sft_all_t64=$P/test_qwen_sft_all_t64.jsonl $MM_BEST
python eval/score.py --refs "$DATA/dev_eval.parquet" --baseline qwen_zs --out_dir results_qwen/dev --preds \
  qwen_zs=$P/dev_qwen_zs.jsonl qwen_sft_all=$P/dev_qwen_sft_all.jsonl

# 6. 两两比较（配对 bootstrap）
PAIRS="qwen_zs:qwen_sft_700,qwen_sft_700:qwen_sft_all,qwen_sft_all_t64:qwen_sft_all,qwen_sft_all_t128:qwen_sft_all"
[ -n "$MM_BEST" ] && PAIRS="$PAIRS,minimind_f1_all:qwen_sft_all"
python eval/compare_pairs.py --results_dir results_qwen --split test --pairs "$PAIRS"

# 7. 汇总视觉 token、耗时、显存
python - <<'PY'
import glob, json
print(f"{'方案':<24}{'视觉token':>10}{'秒/张':>8}{'显存GB':>8}")
for f in sorted(glob.glob("results/preds/test_qwen*.meta.json")):
    m = json.load(open(f)); n = f.split("test_")[1].replace(".meta.json", "")
    print(f"{n:<24}{m['avg_visual_tokens']:>10.0f}{m['sec_per_image']:>8.3f}{m['peak_mem_GB']:>8.1f}")
PY
echo "完成。结果：results_qwen/test/metrics.json、results_qwen/test/pairwise.json"
