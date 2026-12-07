#!/usr/bin/env bash
# 补充实验（训练环境里跑，约 25 分钟）。回答面试最常追问的三个问题：
#   ① 只改提示词、不训练行不行？        → 强提示词零样本 vs SFT
#   ② LoRA 的秩 r 怎么选？               → 700 张数据上 r = 4 / 16 / 64
#   ③ 低分辨率推理掉点，能靠低分辨率训练补回来吗？
#                                         → 256 token 训练 vs 64 token 训练，都在 64 token 下测
# 用法：QWEN=/root/autodl-tmp/Qwen2.5-VL-3B-Instruct bash qwen_vl/extra.sh 2>&1 | tee logs/extra.log
# 已有的结果会跳过，中断后可以接着跑。
set -euo pipefail
QWEN=${QWEN:?请设置 QWEN=Qwen2.5-VL-3B-Instruct 权重目录}
cd "$(dirname "$0")/.."
DATA=data/out; P=results/preds; mkdir -p "$P" ckpt logs results_qwen
PROMPT2="请用一句不超过10个字的中文描述这张图片，只说主体和动作，例如：一个男孩在草地上踢球。"

infer() {  # infer <名字> <视觉token上限> <lora目录或空> [其他参数...]
  local out="$P/test_$1.jsonl"
  [ -f "$out" ] && { echo "已有 $out，跳过"; return 0; }
  echo "== 生成 $1"
  python qwen_vl/infer.py --model "$QWEN" ${3:+--lora "$3"} --max_tokens "$2" \
      --data "$DATA/test_eval.parquet" --out "$out" "${@:4}" 2>&1 | tail -1
}
train() {  # train <名字> [其他参数...]
  [ -f "ckpt/$1/adapter_config.json" ] && { echo "已有 ckpt/$1，跳过训练"; return 0; }
  echo "== 训练 $1"
  python qwen_vl/train_sft.py --model "$QWEN" --data "$DATA/train_700.parquet" --out "ckpt/$1" "${@:2}" \
      2>&1 | tee "logs/train_$1.log" | tail -2
}

# ① 强提示词零样本
infer qwen_zs_prompt 256 "" --prompt "$PROMPT2"
# ② LoRA 秩（r = 16 就是已有的 qwen_sft_700；lora_alpha = 2r，缩放系数不变）
train qwen_sft_700_r4  --r 4
train qwen_sft_700_r64 --r 64
infer qwen_sft_700_r4  256 ckpt/qwen_sft_700_r4
infer qwen_sft_700_r64 256 ckpt/qwen_sft_700_r64
# ③ 训练分辨率：同样 700 张，分别在 256 / 64 个视觉 token 下训练，都用 64 个 token 测试
train qwen_sft_700_tr64 --max_tokens 64
infer qwen_sft_700_t64      64 ckpt/qwen_sft_700
infer qwen_sft_700_tr64_t64 64 ckpt/qwen_sft_700_tr64

echo "== 打分"
python eval/score.py --refs "$DATA/test_eval.parquet" --baseline qwen_sft_700 --out_dir results_qwen/extra/test --preds \
  qwen_zs=$P/test_qwen_zs.jsonl qwen_zs_prompt=$P/test_qwen_zs_prompt.jsonl \
  qwen_sft_700=$P/test_qwen_sft_700.jsonl qwen_sft_700_r4=$P/test_qwen_sft_700_r4.jsonl \
  qwen_sft_700_r64=$P/test_qwen_sft_700_r64.jsonl qwen_sft_700_t64=$P/test_qwen_sft_700_t64.jsonl \
  qwen_sft_700_tr64_t64=$P/test_qwen_sft_700_tr64_t64.jsonl qwen_sft_all=$P/test_qwen_sft_all.jsonl
python eval/compare_pairs.py --results_dir results_qwen/extra --split test --pairs \
  "qwen_zs:qwen_zs_prompt,qwen_zs_prompt:qwen_sft_700,qwen_sft_700_r4:qwen_sft_700,qwen_sft_700:qwen_sft_700_r64,qwen_sft_700_t64:qwen_sft_700_tr64_t64"
echo "== 可训练参数"
grep -h "可训练参数" logs/train_qwen_sft_700*.log || true
echo "完成。"
