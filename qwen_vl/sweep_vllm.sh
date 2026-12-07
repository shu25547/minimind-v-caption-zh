#!/usr/bin/env bash
# vLLM 并发扫描（vLLM 环境里跑，约 15 分钟）：并发 1 / 4 / 16 / 64 下 BF16 和 FP8 的延迟与吞吐。
# 回答：并发越高，单个请求延迟和整体吞吐怎么变？FP8 的优势在高并发下会不会更明显？
# 用法：bash qwen_vl/sweep_vllm.sh 2>&1 | tee logs/sweep.log
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-ckpt/qwen_sft_all_merged}; N=${N:-400}
mkdir -p results/sweep logs
for PREC in bf16 fp8; do
  Q=""; [ "$PREC" = fp8 ] && Q="--quantization fp8"
  echo "== 启动 vLLM（$PREC）"
  vllm serve "$MODEL" --served-model-name qwen_sft --max-model-len 2048 $Q \
    --limit-mm-per-prompt '{"image":1}' --mm-processor-kwargs '{"min_pixels":3136,"max_pixels":200704}' \
    --gpu-memory-utilization 0.85 --port 8000 > "logs/sweep_${PREC}.log" 2>&1 &
  PID=$!; ok=0
  for i in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null; then ok=1; break; fi
    if ! kill -0 $PID 2>/dev/null; then break; fi
    sleep 5
  done
  if [ $ok -ne 1 ]; then echo "!!! vLLM 没启动起来"; tail -30 "logs/sweep_${PREC}.log"; kill $PID 2>/dev/null || true; exit 1; fi
  for C in 1 4 16 64; do
    OUT=results/sweep/${PREC}_c${C}.jsonl
    [ -f "${OUT%.jsonl}.meta.json" ] && { echo "已有 $OUT，跳过"; continue; }
    echo "== $PREC 并发 $C"
    python qwen_vl/bench_client.py --data data/out/test_eval.parquet --n "$N" --concurrency "$C" --out "$OUT" | tail -1
  done
  kill $PID; wait $PID 2>/dev/null || true; sleep 10
done
python - <<'PY'
import json
print(f"{'精度':<6}{'并发':>5}{'P50(s)':>9}{'P90(s)':>9}{'吞吐(张/秒)':>13}")
for p in ("bf16", "fp8"):
    for c in (1, 4, 16, 64):
        m = json.load(open(f"results/sweep/{p}_c{c}.meta.json"))
        print(f"{p:<6}{c:>5}{m['latency_p50_s']:>9.3f}{m['latency_p90_s']:>9.3f}{m['throughput_img_per_s']:>13.1f}")
PY
