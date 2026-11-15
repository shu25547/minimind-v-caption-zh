#!/usr/bin/env bash
# 手册第 1–3 步合在一起：拉代码 → 下权重 → 下数据 → 适配层自检 → 数据准备 → 短训练。
# 用法（在 tmux 里）：
#   cd /root/autodl-tmp && unzip -o mmv_upgrade.zip && bash mmv_upgrade/setup_and_smoke.sh
# 任何一步出错都会立刻停下，并告诉你停在哪一步。已经完成的步骤重跑时会自动跳过。
set -euo pipefail
trap 'echo; echo "!!! 在上面这一步出错停下了。把最后 20 行截图发给我。"' ERR

ROOT=/root/autodl-tmp
MM=$ROOT/minimind-v
HERE=$ROOT/mmv_upgrade
RAW_DIR=$ROOT/m3it/data/captioning/flickr8k-cn
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-$ROOT/hf_cache}

echo "== 1/6 拉 MiniMind-V 代码（固定版本 1862b633）"
if [ ! -d "$MM/.git" ]; then
  cd "$ROOT"
  if [ -f /etc/network_turbo ]; then set +u; source /etc/network_turbo; set -u; fi   # AutoDL 自带的 GitHub 加速
  git clone https://github.com/jingyaogong/minimind-v "$MM"
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true        # 关掉加速，避免影响后面的国内下载
fi
cd "$MM" && git checkout -q 1862b633fc082a723e78dbead9777545f09d960c && git log --oneline -1
grep -q "export MM=" ~/.bashrc || echo "export MM=$MM" >> ~/.bashrc

echo "== 2/6 下载视觉编码器和官方 SFT 权重（魔搭）"
cd "$MM"
[ -f model/siglip2-base-p32-256-ve/config.json ] || modelscope download --model gongjy/siglip2-base-p32-256-ve --local_dir ./model/siglip2-base-p32-256-ve
[ -f out/sft_vlm_768.pth ] || modelscope download --model gongjy/minimind-3v-pytorch sft_vlm_768.pth --local_dir ./out
ls -lh out/sft_vlm_768.pth

echo "== 3/6 下载 Flickr8K-CN（M3IT，约 420MB）"
cd "$HERE"
[ -f "$RAW_DIR/test.jsonl" ] || python data/download_m3it.py --out "$ROOT/m3it"
ls -lh "$RAW_DIR"

echo "== 4/6 指标自检 + 适配层自检（应打印一句描述狗和气球的中文）"
python tests/test_metrics.py
python mm_adapter.py --minimind_dir "$MM" --weight sft_vlm --image "$MM/dataset/eval_images/image-01-golden-dog-balloons.jpg"

echo "== 5/6 数据准备（官方划分 6000/1000/1000，训练集 700 / 2000 / 全量）"
[ -f data/out/test_eval.parquet ] || python data/prepare_data.py --inputs "$RAW_DIR/*.jsonl" --out_dir data/out --train_sizes 700,2000,all --split_by_file
ls -lh data/out

echo "== 6/6 短训练：700 条 × 1 轮，量真实速度"
cd "$MM/trainer"
START=$(date +%s)
python train_sft_vlm.py --from_weight sft_vlm --save_weight smoke --freeze_llm 1 \
  --data_path "$HERE/data/out/train_700.parquet" --epochs 1 --batch_size 4 --max_seq_len 512 --log_interval 20 \
  2>&1 | tee "$HERE/logs_smoke.txt"
END=$(date +%s)
ls -lh "$MM/out/smoke_768.pth" && rm -f "$MM/out/smoke_768.pth"
echo
echo "=========== 冒烟测试全部通过 ==========="
echo "700 条 × 1 轮用时：$(( (END-START)/60 )) 分 $(( (END-START)%60 )) 秒"
echo "把这一屏截图发给我，然后就可以跑主实验："
echo "  cd $HERE && RAW=\"$RAW_DIR/*.jsonl\" MM=$MM bash run_all.sh 2>&1 | tee logs/run_all.log"
