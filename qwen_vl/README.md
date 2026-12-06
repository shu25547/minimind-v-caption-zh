# 项目 A 升级：Qwen2.5-VL-3B 中文图像描述（SFT + 视觉 token 消融 + vLLM 部署）

在原来 MiniMind-V 实验（同一份数据、同一个测试集、同一套 CIDEr-D 评测）的基础上，换成工业界常用规模的视觉语言模型 Qwen2.5-VL-3B（ViT 视觉编码器），做三件事：

1. **LoRA SFT**：让模型从「写长段描述」变成「一句话简短中文描述」，并和 MiniMind-V 在同样 700 张数据上对比。
2. **视觉 token 消融**：同一个模型只降低输入分辨率（256 → 128 → 64 个视觉 token），看效果、速度、显存怎么换。
3. **vLLM 部署**：合并 LoRA，起 OpenAI 兼容的推理服务，测 BF16 和 FP8 两种精度的延迟、吞吐和效果损失。

方法只有 SFT，和项目 B 的 SFT 是同一套东西，不需要学新算法。

## 0. 环境（AutoDL RTX 4090，约 15 分钟）

镜像选 PyTorch 2.x / Python 3.10+ / CUDA 12.x。transformers 固定在 4.x：5.x 改了训练参数，脚本是按 4.x 写的。

```bash
cd /root/autodl-tmp/mmv_upgrade && git pull          # 拿到 qwen_vl/ 目录
pip install "transformers>=4.51,<5" peft accelerate pyarrow pandas pillow
# 下载模型（国内用 ModelScope 更快，约 7.5GB）
pip install modelscope
modelscope download --model Qwen/Qwen2.5-VL-3B-Instruct --local_dir /root/autodl-tmp/Qwen2.5-VL-3B-Instruct
export QWEN=/root/autodl-tmp/Qwen2.5-VL-3B-Instruct
```

数据直接用 MiniMind-V 部分已经切好的 `data/out/`（train_700 / train_all / dev_eval / test_eval）。

## 1. 冒烟测试（5 分钟，先确认能跑通）

```bash
python qwen_vl/infer.py --model $QWEN --data data/out/test_eval.parquet --out /tmp/zs_smoke.jsonl --limit 16
python qwen_vl/train_sft.py --model $QWEN --data data/out/train_700.parquet --out /tmp/sft_smoke --limit 64 --epochs 1
python qwen_vl/infer.py --model $QWEN --lora /tmp/sft_smoke --data data/out/test_eval.parquet --out /tmp/sft_smoke.jsonl --limit 16
head -3 /tmp/zs_smoke.jsonl /tmp/sft_smoke.jsonl
```

看三件事：零样本的描述应该比较长；训练日志里 loss 在下降，并打印出可训练参数占比；SFT 后描述变短。任何一步报错，把报错发给我。

## 2. 一键跑完（约 2 小时）

```bash
QWEN=$QWEN bash qwen_vl/run_qwen.sh 2>&1 | tee logs/run_qwen.log
```

依次做：零样本 → SFT（700 张、全量）→ 生成 → 视觉 token 64 / 128 消融 → 开发集复核 → 打分 → 两两比较 → 汇总速度和显存。中断了直接重跑，已完成的步骤会跳过。

**跑完把这三样发给我**：`results_qwen/test/metrics.json`、`results_qwen/test/pairwise.json`、终端最后打印的「视觉 token / 秒每张 / 显存」表。

## 3. 部署（约 1 小时，建议单独建一个环境，避免 vLLM 改动训练环境的 torch 版本）

```bash
python qwen_vl/merge_lora.py --model $QWEN --lora ckpt/qwen_sft_all --out ckpt/qwen_sft_all_merged

python -m venv /root/autodl-tmp/vllm_env && source /root/autodl-tmp/vllm_env/bin/activate
pip install vllm openai pandas pyarrow pillow numpy

# BF16 服务（新版 vLLM 的写法；如果报参数错误，把 --limit-mm-per-prompt 改成 image=1）
vllm serve ckpt/qwen_sft_all_merged --served-model-name qwen_sft --max-model-len 2048 \
  --limit-mm-per-prompt '{"image":1}' --gpu-memory-utilization 0.85 --port 8000 &
# 等终端出现 "Application startup complete" 后：
python qwen_vl/bench_client.py --data data/out/test_eval.parquet --n 200 --concurrency 8 \
  --out results/preds/test_qwen_vllm_bf16.jsonl
nvidia-smi --query-gpu=memory.used --format=csv     # 记下显存
kill %1

# FP8 服务（4090 支持 FP8；在线量化，不需要额外校准数据）
vllm serve ckpt/qwen_sft_all_merged --served-model-name qwen_sft --max-model-len 2048 --quantization fp8 \
  --limit-mm-per-prompt '{"image":1}' --gpu-memory-utilization 0.85 --port 8000 &
python qwen_vl/bench_client.py --data data/out/test_eval.parquet --n 200 --concurrency 8 \
  --out results/preds/test_qwen_vllm_fp8.jsonl
nvidia-smi --query-gpu=memory.used --format=csv
kill %1
deactivate

# 两种精度在同样 200 张图上的效果
python eval/score.py --refs data/out/test_eval.parquet --baseline bf16 --out_dir results_qwen/vllm --preds \
  bf16=results/preds/test_qwen_vllm_bf16.jsonl fp8=results/preds/test_qwen_vllm_fp8.jsonl
```

**发给我**：两个 `.meta.json`（延迟 P50 / P90、吞吐）、两次 `nvidia-smi` 的显存、`results_qwen/vllm/metrics.json`。

## 每个脚本在做什么（面试要讲得出来）

| 文件 | 做什么 | 面试可能问 |
| --- | --- | --- |
| `common.py` | 读数据、拼 Qwen 对话格式；视觉 token = 像素 / (28×28) | 为什么是 28×28？（ViT patch 14×14，再 2×2 合并成一个 token） |
| `train_sft.py` | 冻结 ViT 和投影层，只在语言模型的 q/k/v/o/gate/up/down 上加 LoRA；只对回答部分算 loss | 为什么不动视觉编码器？（任务要改的是说法，看图能力已经够；MiniMind-V 实验也说明「怎么说」由语言模型决定）为什么正则里要排除 visual？（视觉 MLP 也叫 gate/up/down_proj） |
| `infer.py` | 左填充批量生成；记录每张图的视觉 token 数、耗时、峰值显存 | 为什么生成要左填充？（新 token 接在序列末尾，右填充会让 pad 夹在中间） |
| `run_qwen.sh` | 串起全部实验，并和 MiniMind-V 放进同一张表 | 怎么保证可比？（同一测试集、同一 CIDEr IDF、配对 bootstrap） |
| `merge_lora.py` | 把 BA 加回 W，变成普通权重给 vLLM 用 | 合并前后结果一样吗？（数学上等价，只有数值精度差异） |
| `bench_client.py` | 并发请求 vLLM 服务，测延迟和吞吐，同时存下描述算分 | vLLM 为什么快？（PagedAttention 管理 KV cache + 连续批处理） |
