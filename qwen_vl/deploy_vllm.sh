#!/usr/bin/env bash
# vLLM 部署对比：同一个合并好的模型，分别用 BF16 和 FP8 起服务，测延迟、吞吐、权重显存和效果。
# 用法（在 vLLM 环境里）：bash qwen_vl/deploy_vllm.sh
# 前提：已经在训练环境里运行过 merge_lora.py，得到 ckpt/qwen_sft_all_merged
# 视觉 token 上限和训练、评测一致：max_pixels = 256 × 28 × 28 = 200704
# 显存说明：vLLM 启动时会按 --gpu-memory-utilization 预先占满显存（留给 KV cache），
#           所以 nvidia-smi 看到的数两种精度差不多；真正可比的是日志里「模型权重占了多少」。
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-ckpt/qwen_sft_all_merged}
N=${N:-1000}; CONC=${CONC:-16}
mkdir -p results/preds logs

for PREC in bf16 fp8; do
  OUT=results/preds/test_qwen_vllm_${PREC}.jsonl
  if [ -f "$OUT" ]; then echo "已有 $OUT，跳过"; continue; fi
  Q=""; [ "$PREC" = fp8 ] && Q="--quantization fp8"
  echo "== 启动 vLLM（$PREC）"
  vllm serve "$MODEL" --served-model-name qwen_sft --max-model-len 2048 $Q \
    --limit-mm-per-prompt '{"image":1}' \
    --mm-processor-kwargs '{"min_pixels":3136,"max_pixels":200704}' --gpu-memory-utilization 0.85 --port 8000 > "logs/vllm_${PREC}.log" 2>&1 &
  PID=$!
  ok=0
  for i in $(seq 1 120); do   # 最多等 10 分钟
    if curl -sf http://127.0.0.1:8000/health >/dev/null; then ok=1; break; fi
    if ! kill -0 $PID 2>/dev/null; then break; fi
    sleep 5
  done
  if [ $ok -ne 1 ]; then echo "!!! vLLM 没启动起来，日志结尾："; tail -30 "logs/vllm_${PREC}.log"; kill $PID 2>/dev/null || true; exit 1; fi
  echo "== 压测（$N 张图，并发 $CONC）"
  python qwen_vl/bench_client.py --data data/out/test_eval.parquet --n "$N" --concurrency "$CONC" --out "$OUT"
  echo "== 显存（$PREC）"
  grep -iE "model loading took|model weights took|KV cache" "logs/vllm_${PREC}.log" | tail -4 | tee "logs/vllm_${PREC}_mem.txt" || true
  kill $PID; wait $PID 2>/dev/null || true; sleep 10
done

echo "== 汇总"
python - <<'PY'
import json
for p in ("bf16", "fp8"):
    m = json.load(open(f"results/preds/test_qwen_vllm_{p}.meta.json"))
    print(p, json.dumps(m, ensure_ascii=False))
PY
echo "完成。下一步回到训练环境打分（命令见 README 第 3 节最后一段）。"
