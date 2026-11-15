# MiniMind-V 中文图像描述：可训练参数消融与数据规模实验

在开源小型多模态模型 [MiniMind-V](https://github.com/jingyaogong/minimind-v)（语言模型 + 投影层约 65M 参数，视觉编码器 SigLIP2 冻结）上，用公开的中文图像描述数据做监督微调，回答两个问题：

1. **小数据下应该放开哪些参数？** 只训投影层 / 投影层 + 语言模型首末层 / 语言模型全参。
2. **数据量增加能带来多少提升？** 700 / 2000 / 5999 张训练图。

所有比较都在同一个 1000 张图的测试集上做，用配对 bootstrap 判断差异是否显著。

![结果总览](results/test/summary.png)

## 结果（测试集 1000 张）

| 方案 | 可训练参数 | 训练图片 | CIDEr-D | 95% CI | BLEU-4 | 平均长度（字） |
| --- | --- | --- | --- | --- | --- | --- |
| 原始权重（未微调） | — | — | 0.00 | [0.00, 0.00] | 0.011 | 70.0 |
| 仅投影层 | 1.2M | 700 | 0.34 | [0.29, 0.39] | 0.026 | 26.5 |
| 投影层 + 首末层 | 15.9M | 700 | 1.65 | [1.52, 1.79] | 0.204 | 8.6 |
| 语言模型全参 | 65.1M | 700 | 1.70 | [1.56, 1.84] | 0.205 | 8.7 |
| 投影层 + 首末层 | 15.9M | 2000 | 1.79 | [1.64, 1.93] | 0.219 | 8.3 |
| 投影层 + 首末层 | 15.9M | 5999 | **1.96** | [1.81, 2.11] | **0.235** | 8.4 |

参考描述平均长度 8.1 字。CIDEr-D 按字切分，IDF 用测试集参考描述建立，每张图只有一条参考描述。

**两两比较（配对 bootstrap，10000 次重采样，双侧 p）**——`results/{test,dev}/pairwise.json`

| 比较 | 测试集 ΔCIDEr-D [95% CI] | p | 开发集 ΔCIDEr-D [95% CI] | p |
| --- | --- | --- | --- | --- |
| 首末层 − 仅投影层（700） | +1.31 [+1.19, +1.44] | <0.001 | +1.28 [+1.16, +1.41] | <0.001 |
| 全参 − 首末层（700） | +0.05 [−0.03, +0.14] | 0.22 | −0.10 [−0.19, −0.01] | 0.03 |
| 2000 张 − 700 张 | +0.14 [+0.04, +0.24] | 0.008 | +0.11 [+0.02, +0.21] | 0.02 |
| 5999 张 − 2000 张 | +0.17 [+0.07, +0.27] | 0.001 | +0.15 [+0.05, +0.25] | 0.005 |

## 主要发现

1. **只训投影层改不了语言风格。** 原始权重是在长段描述上训练的，输出平均 70 字；只训投影层（1.2M 参数）后仍有 26.5 字，CIDEr-D 只有 0.34。放开语言模型的第一层和最后一层（15.9M）后，输出长度降到 8.6 字、接近参考描述，CIDEr-D 提升到 1.65。投影层决定“看到什么”，而“怎么说”需要动语言模型。
2. **700 张图时，全参微调没有带来稳定收益。** 全参训练损失最低（0.93 vs 首末层 1.13），但测试集上和首末层方案的差异不显著（p = 0.22），开发集上反而略低（p = 0.03）。两个集合方向相反，说明这点差异主要是噪声；用 4 倍的可训练参数换不来提升，小数据下首末层方案性价比更高。
3. **数据量是目前最有效的杠杆，且还没饱和。** 固定首末层方案，训练图从 700 → 2000 → 5999，CIDEr-D 从 1.65 → 1.79 → 1.96，每一步都显著；数据每增加约 3 倍提升约 0.15，曲线在对数坐标下接近直线。
4. **单参考评测会低估合理的描述。** 例如参考是“水中的孩子”，模型输出“一个男孩在游泳”，CIDEr-D 接近 0。所以这里只比较方案之间的相对差异并做配对检验，不把绝对分数和其他论文比。另一个可见的问题是描述趋同：1000 张图只产生 564 种不同描述，“一个人在滑雪。”出现 21 次。
5. **单点置信区间重叠不代表差异不显著。** 图中相邻数据规模的区间有重叠，但配对检验显著——同一张图对两个模型的难度相同，配对消掉了图片难度带来的方差。

## 复现

环境：AutoDL RTX 4090，PyTorch 2.5.1，transformers 4.57.6，datasets 3.6.0，pyarrow 23.0.0。MiniMind-V 固定在 commit `1862b633`。

```bash
# 1. 本仓库放到固定位置（脚本里写死了 /root/autodl-tmp 下的路径）
cd /root/autodl-tmp && git clone https://github.com/shu25547/minimind-v-caption-zh mmv_upgrade && cd mmv_upgrade
pip install -r requirements.txt pyarrow==23.0.0

# 2. 准备 + 冒烟测试，6 步：拉 MiniMind-V（固定 commit）→ 下载权重 → 下载 M3IT flickr8k-cn
#    → 适配层自检 → 数据准备 → 短训练。出错会停在那一步，重跑会跳过已完成的步骤。
bash setup_and_smoke.sh

# 3. 一键跑完：数据切分 → 5 组训练 → 开发/测试集生成 → 打分 → 报告
RAW="/root/autodl-tmp/m3it/data/captioning/flickr8k-cn/*.jsonl" MM=/root/autodl-tmp/minimind-v \
  bash run_all.sh 2>&1 | tee logs/run_all.log

# 4. 两两比较和总结图
python eval/compare_pairs.py --split test && python eval/compare_pairs.py --split dev
python viz/plot_summary.py
```

单卡 4090 全流程约 1.5 小时。训练设置：3 个 epoch，batch size 4，学习率 5e-6（余弦衰减到 10%），最长 512 token；生成用贪心解码。

## 数据

- 来源：[M3IT](https://huggingface.co/datasets/MMInstruction/M3IT) 的 `captioning/flickr8k-cn`，按其 train / val / test 文件切分。
- 按图片字节 md5 去重后共 7999 张：训练 5999、开发 1000、测试 1000，三者图片不重叠。
- 700 / 2000 张的训练子集从 5999 张里用固定随机种子（42）抽取。
- 开发集只用于检查结论是否一致，所有结论以测试集为准，测试集没有参与任何选择。

## 文件

| 文件 | 作用 |
| --- | --- |
| `mm_adapter.py` | 封装 MiniMind-V 的加载、图像预处理和生成（64 个图像占位 token） |
| `data/download_m3it.py` / `data/prepare_data.py` | 下载数据；去重、切分、生成训练子集和评测文件 |
| `run_all.sh` | 一键跑完全部实验；已有权重或预测文件会跳过，可中断后接着跑 |
| `eval/generate_captions.py` | 批量生成描述 |
| `eval/metrics.py` | BLEU-4、CIDEr-D（含 TF-IDF、clip 和长度惩罚）的实现，`tests/test_metrics.py` 有单元测试 |
| `eval/stats.py` / `eval/score.py` | bootstrap 置信区间、配对检验，汇总成 `metrics.json` 和逐样本 `per_sample.csv` |
| `eval/compare_pairs.py` | 微调方案之间的两两配对比较 |
| `viz/build_report.py` / `viz/plot_summary.py` | 网页报告 `results/test/report.html` 和上面的总结图 |
| `logs/` | 5 组训练日志 |

## 还没做的

以下代码已写好但**本仓库的结果里没有跑**，不要把它们当成已有结论：

- `rl/grpo_caption.py`：以 CIDEr-D 为奖励的 GRPO 强化学习（`run_all.sh` 里 `GRPO=1` 开启）。
- `eval/llm_judge.py`、`eval/make_human_sheet.py`：大模型裁判和人工评分，用来检验 CIDEr-D 与人类判断是否一致。
- 失败案例的人工分类（物体错 / 动作错 / 数量错 / 合理但用词不同）。
