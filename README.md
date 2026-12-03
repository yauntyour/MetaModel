# MetaModel V9：MoLA 全稀疏路由语言模型

**MetaModel** 是 [MoLA（Mixture of Layer/Active）](https://github.com/yauntyour/MoLA) 架构的 V9 发布版本。MoLA 把 FFN 容量集中到专家库，再用稀疏路由按 token 取用：

- **58,883,203 物理参数存储，16,473,600 decoder 矩阵参数/token 激活（28.0%）**；
- **每层 64 条 up/down 专家对组合（E²=64），单 token 只有 k²=4 条有效组合（2 up + 2 down 投影）**；实测语料覆盖 58/64（91%），每 token 有效专家对 4.90；
- **216 种层执行顺序（(3!)³）**，由 LayerRouter 按序列选择；每层仍执行一次，不减少计算；
- **10B token** 中英代码数学 6 源静态混合（1 epoch），V9-Base 最佳验证 **BPB 1.1607 / CE 3.1359**（step 79,000）；
- SFT 对话模型最佳验证 **CE 2.8480**（loss 2.9327，step 900）；附 60 项云端对照实验的原始 metrics。

> 容量口径：`E²` 与 `(N!)^R` 是跨样本容量上界，不是参数量或单 token 容量；`310.48M 等效参数（5.273×）`只是专家对容量换算，不能用于显存、tok/param 或 Chinchilla 配比。详见下文「容量与稀疏特性」。

本仓库只包含**代码与文档**；模型权重、tokenizer 与实验数据托管在 HuggingFace：

- 模型权重 / tokenizer：<https://huggingface.co/Yauntyours/MetaModel>
- 实验数据与原始指标：<https://huggingface.co/datasets/Yauntyours/MetaModel-Experiments>
- 代码仓库：<https://github.com/yauntyour/MetaModel>

![V9 预训练与 SFT 曲线](docs/figures/v9_pretrain_continue_loss.png)

## 容量与稀疏特性

### 存储 vs 激活

| 指标 | 数值 | 说明 |
| --- | ---: | --- |
| 物理存储 `P_store` | 58,883,203 | 权重、优化器状态与显存 |
| 每 token 激活 `P_active` | 16,473,600（**28.0%**） | 13 层 decoder 矩阵：注意力 + top-2 专家 + 共享 FFN |
| 含 tied head 的激活 | 31,833,600（54.1%） | 输出投影按词表稠密计算 |
| 专家存储 | 35,942,400（**61.0%**） | 容量集中在 FFN 专家库 |
| 专家激活率 | **25.0%** | 每层每阶段 8 选 2 |

MoA 的交换是「存 E 个专家，算 top-k 个」：up/down 独立路由，单层组合空间 64，而单 token 只执行 2 个 up + 2 个 down 投影。V9 把 61% 的物理参数放在专家里，decoder 矩阵激活率压到 28%；专家存储约为每 token 激活专家容量的 **4 倍**（top-2 / E=8）。这是 MoLA 在结构层面的稀疏容量优势，代价是路由开销与专家存储。

### 组合容量与实测

| 指标 | 数值 | 用途 |
| --- | ---: | --- |
| 专家对空间 `C_pair@space` | 64/层（`E²`） | 跨样本组合容量 |
| 单 token 专家对 `C_pair@token` | 4（`k²`），实测 4.90 | 单次前向实际组合数 |
| 语料级 pair 覆盖 | 58/64（**91%**） | 64 条组合中实际被使用的比例 |
| 层序空间 `C_path` | 216（`(3!)³`） | 3 个 R 块各 3 层排列 |
| Pair capacity 等效 | 310,480,003（5.273×） | 容量换算系数，**不是参数量** |

![MoA 两阶段专家路由](assets/MoA.svg)

在 16,384 个真实 token 上挂 hook 的实测（13 层平均）：

- up/down 路由熵 **1.156 / 1.215 nats**（最大值 ln8 = 2.079）；
- 有效专家数 **3.24 / 3.42（共 8）**，约 4 成专家承担主要质量；
- 每 token 有效专家对 **4.90 / 64**，与 `k²=4` 同量级；
- 最大单 pair 质量 **0.369**，单一组合可占 1/3 以上。

这说明 MoLA 的容量优势主要在**跨样本的组合多样性**：64 条路径中 91% 被语料使用，但单 token 只付 4 条路径的计算；`E²` 不能当作「每 token 64 个专家」来理解。

### 层序多样性

![LayerRouter 序列级层序路由](assets/FSRM.svg)

- 3 个 routed block，每块 3 层，排列空间 `3! = 6`，合计 **216 种层序**；
- 路由按序列执行：同一序列内所有 token 共享一种层序；训练用 Gumbel-Softmax 采样，推理用 argmax；
- 每层仍恰好执行一次，层路由**不减少计算**，增加的是顺序自适应与跨样本路径多样性；
- V9 训练日志：`route_unique_fraction=1.0`、`dead=0`、位置频率偏差约 `0.045`、路径多样性 `0.94–0.98`，路由器在 9 个位置上保持均衡。

> **边界**：支线对照使用的是 **V8 及更早的单栈 MoLA**，不是 V9 的 R 布局。60 项结果中 total-matched Dense 的最终 CE 最低（S/M/L：4.7893 / 4.3030 / 3.9868），但它匹配的是**存储参数**而非每 token 计算（active 为 MoLA static 的 1.55–2.64×）；`active-matched` 下互有胜负。MoLA 的容量优势尚未在短预算下转化为稳定质量胜势，需要 V9 架构上的更长预算验证；详见下文「支线对照实验」。

## 发布内容

| 目录 | 内容 |
| --- | --- |
| 根目录 | `model.py`（MoA + LayerRouter）、`train.py`、`train_sft.py`、`run.py`、`chat.py`、`sft_data.py`、`param_calculator.py` |
| [`configs/`](configs/) | V9 主运行、续训、稳定性代理实验与 SFT 的作业配置 |
| [`datasets/`](datasets/) | 语料构建脚本、6 源混合 spec、manifest（token 二进制不分发） |
| [`docs/`](docs/) | 完整架构文档、HF 模型卡/数据集卡、checkpoint 谱系 |
| HuggingFace 模型仓 | 4 个发布权重 + 3 套 tokenizer + `MANIFEST.json` / `SHA256SUMS`，下载到本地 `weights/`、`tokenizer/` |
| HuggingFace 数据集仓 | `archives/`、`analysis/` 等实验日志、指标、报告与曲线 |

## 模型与训练

### V9-Base 配置

| 项 | 值 |
| --- | --- |
| 布局 | `S + R[3] + S + R[3] + S + R[3] + S`（4 个 anchor，3 个 routed block，每块 3 层） |
| 注意力 | anchor 层标准因果注意力；R 块内分块线性注意力（chunk 256） |
| MoA | E=8 专家，up/down 两阶段 top-2 路由，SwiGLU，`H=480`，64 条专家对/层 |
| 层路由 | 序列级 Gumbel-Softmax 排列，216 种层序（(3!)³）；每层恰好执行一次 |
| 词表 / 上下文 | 64,000（`tokenizer/yi64k`）/ 训练 2048 |
| 物理参数 | 58,883,203（专家存储 35.94M，占 61.0%；每 token 激活 16.47M，28.0%） |
| 每 token 激活 | 16,473,600（decoder 矩阵，28.0%；含 tied head 31.83M，54.1%） |

### V9 10B 预训练

主运行从 1B checkpoint 初始化，3×L20，98,304 tok/step（3 × 8 × 2 × 2048），OneCycle 3e-4 → 3e-6，AdEMAMix `alpha=4`，seq 2048，`z_loss=0`。

| 检查点 | step | 累计 token | val loss | val CE | BPB |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`v9_base_best_79k.pt`（发布）** | 79,000 | 7.766B | **3.1823** | **3.1359** | **1.1607** |
| 98k（未发布） | 98,000 | 9.634B | 3.6239 | 3.5814 | 1.3256 |
| **`v9_base_final_10b.pt`（续训后最终）** | +34,089 | 10.000B | 3.2637 | 3.2190 | 1.1914 |

- 主运行在 98,052 步被手动停止（stop file），此后指标单调变差；最佳点固定在 79k。
- 为补齐 10B，从 79k best 以余弦 5.65e-5 → 3e-6、`z_loss=2e-6` 续训 34,089 步（2×L20，65,536 tok/step）。续训段最佳 CE 3.1727 / BPB 1.1743 出现在 step 2,000（该 best 权重未归档），最终点仍低于 79k best。
- 79k 时约 132 token/物理参数、471 token/激活参数；跑满 10B 为 170 / 607。

### SFT 对话模型

`train_sft.py`：assistant-only label、`<|im_start|>/<|im_end|>` 模板，seq 1024、batch 8、grad_accum 4、2 epochs（998 步）、lr 1e-5 → 1e-6。`sft_mix_v2` 含 116,284 训练对话（16.33M token）与 1,700 验证对话（261,473 token）。

| 权重 | 初始化 | 最佳 val CE | val loss | step |
| --- | --- | ---: | ---: | ---: |
| **`v9_sft_best.pt`（发布）** | 续训 best（≈79k base） | **2.8480** | 2.9327 | 900 |
| `v9_sft_final.pt`（对照） | 10B final | 3.0831 | 3.1748 | 998 |

- best-init 的 SFT 与更早 `v9_sft_mix_v2_79k` 结果完全一致（2.8480），说明续训 best 权重对 SFT 的行为≈原 79k base。
- final-init 明显更差（+0.235 CE），证明退化来自预训练最终权重而非 SFT 配方。
- 诚实说明：59M 参数 + 64k 词表（ embedding 占 26%）下，SFT 仍属欠拟合（train CE 2.79 / val CE 2.85）；对话可识别格式，但能力有限，常见复读。

### 支线对照实验（60 runs）

2026-11 在单张 L20 上完成 60 项正式对照：333,616 步 / 10.932B tokens / 48.78 GPU 小时；S/M/L 三规模各 200M token、2 seeds。各 arm 最终验证 CE（越低越好）：

| 规模 | MoLA static | MoLA full | Dense total-matched | MoE active-matched | MoE total-matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 5.0841 | 5.2885 | **4.7893** | 5.0436 | 5.1477 |
| M | 4.4578 | 4.6000 | **4.3030** | 4.3767 | 4.4267 |
| L | 4.0885 | 4.3417 | **3.9868** | 4.0870 | 4.1141 |

#### 怎么读这张表：total-matched ≠ compute-matched

`total-matched` 只匹配**存储参数**，不匹配每 token 激活计算。S/M/L 下 Dense total-matched 的 active 参数为 **13.37M / 54.26M / 152.04M**，是 MoLA static（8.65M / 25.95M / 57.67M）的 **1.55× / 2.09× / 2.64×**。它 CE 更低，同时混合了“架构差异”和“每 token 计算更多”两个因素，不能单独归因于架构。

按每 token 计算对齐的 `active-matched` 对照：

| 规模 | active 参数 | MoLA static | Dense active-matched | MoE active-matched |
| --- | ---: | ---: | ---: | ---: |
| S | ≈8.65M | 5.0841 | **4.9026** | 5.0436 |
| M | ≈25.95M | 4.4578 | 4.3975 | **4.3767** |
| L | ≈57.67M | **4.0885** | 4.1530 | 4.0870 |

- 计算匹配下并非 Dense 全胜：S/M 上 Dense active 更好，L 上 MoLA static 更好。
- MoE active 在 S/M 优于 static、L 基本持平；但这是靠更多总参数换来的（S/M/L 总参数 +7.9% / +17.9% / +25.5%）。
- `active-matched` 只对齐激活，不约束存储：Dense active 的总参数更少（25.04M / 50.53M / 90.45M），MoE active 的总参数更多（32.12M / 93.02M / 232.05M）。
- 因此 `total-matched Dense CE 最低` 更准确的解读是：**同等存储预算下，把参数花在稠密激活上更划算**；它不能单独证明 MoLA 机制更差，也不能证明 active-matched 下 MoLA 更好。

#### 与 V9 架构的差异（重要）

支线 suite 的 MoLA 臂是 **V8 及更早的单栈架构**，不是当前 V9 的 `R` 层蛋糕；MoE / Dense 臂则是另外的对照架构。两者的关键差异：

| 项 | 支线（S/M/L） | V9 发布模型 |
| --- | --- | --- |
| 模型栈 | 单栈 `n_layers=6/8/10`，**无 anchor、无 R 块** | `S + R[3] + S + R[3] + S + R[3] + S`（4 anchor、3 个 R 块） |
| 层路由 | `layer_hops = n_layers`，static / full 两臂 | R 块内 3 层排列，216 种层序 |
| 注意力 | 标准因果注意力 | anchor 标准注意力 + R 块内分块线性注意力（chunk 256） |
| 序列长度 | 8192 | 2048 |
| 训练数据 | 200M token，`mix_bil3b`（3.2B） | 10B token，`mix_v9` 六源 |
| 规模 | d256/384/512，E4/6/8 | d240，L13，E8 |

所以支线结果只能作为**机制方向与量级参考**，不是 V9 的受控消融；不能把这里的 CE 排名或 active-matched 胜负直接外推到 V9。V9 与支线的差异同时混合了架构、数据、序列长度、规模与训练预算多个变量。若要验证 V9 的容量假设，需要在 V9 架构上做同数据、同 checkpoint、多预算的缩放实验。

主要结论：

- **质量**：在存储匹配口径下，total-matched Dense 三个规模均最低；但计算匹配下是互有胜负（见上表）。
- **吞吐**：经典 top-k MoE 比 MoLA static 快 **1.28–1.65×**，但质量优势只在 M 规模稳定。
- **层路由**：在这批 200M token 短预算里，旧版 `MoLA full`（动态层序）不如 `static`，且更慢；该结论**不能直接套到 V9 的 R 块排列路由**。
- 完整表格、误差棒、消融与局限见 HuggingFace 数据集仓中的 `analysis/branch_report/REPORT.md`：<https://huggingface.co/datasets/Yauntyours/MetaModel-Experiments>

```bash
# 下载全部实验归档到 experiments/
hf download Yauntyours/MetaModel-Experiments --repo-type dataset --local-dir experiments
```

## 权重清单

权重与 tokenizer 托管在 HuggingFace 模型仓（<https://huggingface.co/Yauntyours/MetaModel>），用 `SHA256SUMS` 校验；`MANIFEST.json` 记录配置、来源与指标。

| 文件 | 用途 | 关键指标 | SHA256（前 16 位） |
| --- | --- | --- | --- |
| `v9_base_best_79k.pt` | 预训练基座最佳点 | CE 3.1359 / BPB 1.1607 | `7c122f2923295b30` |
| `v9_base_final_10b.pt` | 预训练 10B 最终 | CE 3.2190 / BPB 1.1914 | `e05afb574295e42b` |
| `v9_sft_best.pt` | SFT 对话（推荐） | CE 2.8480 | `132565544713a9d9` |
| `v9_sft_final.pt` | SFT final-init 对照 | CE 3.0831 | `db6ce78d6c0d0b6b` |

```bash
cd weights && sha256sum -c SHA256SUMS
```

## 快速开始

### 环境与下载

```bash
pip install torch numpy tokenizers

# 下载发布权重与清单到 weights/
hf download Yauntyours/MetaModel --include "*.pt" "MANIFEST.json" "SHA256SUMS" --local-dir weights

# 下载 tokenizer
hf download Yauntyours/MetaModel --include "tokenizer/*" --local-dir .
```

Python 3.9+（开发环境 3.12）；CUDA 训练推荐，CPU 可运行但慢。

### 推理

```bash
# 预训练基座续写
python run.py --ckpt weights/v9_base_best_79k.pt \
  --tokenizer tokenizer/yi64k \
  --prompt "人工智能是" --temperature 0.8 --max_new_tokens 64

# SFT 多轮对话
python chat.py --model weights/v9_sft_best.pt \
  --tokenizer tokenizer/yi64k/tokenizer.json
```

`chat.py` 硬编码特殊 token：`<|im_start|>=6`、`<|im_end|>=7`、`<|endoftext|>=2`，只适用于 `yi64k`。脚本内的默认 checkpoint 路径指向旧归档，请始终显式传 `--ckpt/--model`。

### 训练

```bash
# 预训练（需先准备语料 bin 与 manifest，见 datasets/README.md）
python train.py --meta datasets/mix_v9_10b_onecycle_meta.json \
  --d_model 240 --n_heads 8 --n_layers 13 --n_experts 8 --top_k 2 --moe_ratio 2 \
  --num_routed_blocks 3 --seq_len 2048 --batch 8 --grad_accum 2 \
  --lr_schedule onecycle --warmup 0 --lr 3e-4 --min_lr 3e-6 --clip 0.5 \
  --out checkpoints/v9_10b

# SFT（需先准备 sft_mix_v2 的 npz 缓存）
python train_sft.py --init weights/v9_base_best_79k.pt \
  --train_cache datasets/sft_mix_v2_train.npz \
  --val_cache datasets/sft_mix_v2_val.npz \
  --seq_len 1024 --batch 8 --grad_accum 4 --epochs 2 \
  --lr 1e-5 --min_lr 1e-6 --warmup 50
```

多卡用 `torchrun --nproc_per_node=N train.py ...`。完整 CLI 与 checkpoint/resume 语义见 [`docs/architecture.md`](docs/architecture.md)。

### 参数核算

```bash
python param_calculator.py --ckpt weights/v9_sft_best.pt
```

会同时给出物理参数、每 token 激活、专家存储与等效容量，并与公式路径交叉校验。

## 架构摘要

```text
Token IDs → Tied Embedding → S0 → R[1,2,3] → S4 → R[5,6,7] → S8 → R[9,10,11] → S12 → Tied Head
```

- **MoA**：up/down 两阶段独立 top-k 路由；down logits 叠加 up logits 残差；`E` 个专家存储可组合出 `E²` 条专家对路径。
- **LayerRouter**：逐序列读取隐状态摘要，为每个 `R` 块学习 N 层的排列；训练用 Gumbel-Softmax straight-through，推理用 argmax；每层仍执行一次（不是跳层）。
- **损失**：`CE + Σ MoA balance + λ_layer · layer balance`（历史频率 EMA）。
- **容量口径**：`E²` / `(N!)^R` 是跨样本容量上界，不是参数量或单 token 容量；实测 V9 每 token 有效专家对 4.90/64（≈`k²`）。详见架构文档的「实测修正」。

完整推导、CLI 与实现细节见 [`docs/architecture.md`](docs/architecture.md)；示意图见 [`assets/MoA.svg`](assets/MoA.svg)、[`assets/FSRM.svg`](assets/FSRM.svg)。

## 目录结构

```text
MetaModel/
├── model.py                 # MetaModel / MoA / LayerRouter / 注意力
├── train.py                 # 预训练入口（DDP、AdEMAMix、checkpoint）
├── train_sft.py             # assistant-only SFT 入口
├── run.py                   # 单轮续写
├── chat.py                  # 多轮对话
├── sft_data.py              # SFT 编码与缓存
├── param_calculator.py      # 物理/激活/等效容量
├── assets/                  # 架构 SVG
├── configs/                 # 作业配置与实验脚本
├── datasets/                # 语料构建、spec、manifest、SFT 工具
├── tokenizer/               # 从 HF 下载（不入 git）：yi64k / Qwen / Minimind
├── weights/                 # 从 HF 下载（不入 git）：4 个权重 + MANIFEST + SHA256SUMS
├── analysis/                # HF 数据集仓：报告、指标、曲线、容量与路由分析
├── archives/                # HF 数据集仓：训练日志与指标归档
└── docs/                    # 架构文档、HF 模型卡、checkpoint 谱系
```

## 指标口径

- 预训练验证：`mix_v9_code_math_heavy_val.bin`（100M tokens），固定窗口、`eval_batches=128`。
- `val_loss = CE + aux`；`BPB = CE / ln(2) / bytes_per_token`，V9 验证集 `bytes_per_token=3.897951171875`（UTF-8 口径）。
- 支线报告使用最终验证 CE（不是历史最佳值），两 seeds；与 V9 主线的 BPB 不可直接跨语料比较。

## 已知限制

- **不是跳层模型**：层路由只决定顺序，每个样本仍执行全部 13 层。
- **没有 KV cache**：`run.py` / `chat.py` 每生成一个 token 重算整个上下文。
- **生成质量有限**：预训练基座会复读；SFT 欠拟合，适合架构研究而非生产对话。
- **大文件不在 GitHub**：权重、tokenizer 与实验归档托管在 HuggingFace；本仓库只保留代码、文档、配置与数据构建脚本。
- **数据不分发**：token 二进制约 14GB，需按 `datasets/` 脚本重建；manifest 中的 bin 路径对应云端目录，本地使用需调整。
- **`E²` / `(N!)^R` 不是参数量**：不要用于 tok/param、显存或 Chinchilla 配比换算。

## 数据来源

V9 语料来自以下公开数据集（许可遵循上游）：FineWeb-Edu、opencsg/chinese-fineweb-edu-v2、FineMath-4plus、codeparrot/github-code、SmolLM Cosmopedia v2、中文维基。混合比例与筛选规则见 [`datasets/mix_v9_spec.json`](datasets/mix_v9_spec.json)。

## 许可与第三方

| 对象 | 许可 |
| --- | --- |
| 本仓库代码 | [Apache-2.0](LICENSE)，Copyright 2026 Yauntyours |
| 模型权重（HF 模型仓） | Apache-2.0（与代码相同） |
| 实验归档（HF 数据集仓） | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

训练数据遵循各上游许可：

| 数据源 | 上游许可 |
| --- | --- |
| FineWeb-Edu | ODC-By 1.0 |
| chinese-fineweb-edu-v2 | Apache-2.0 |
| FineMath-4plus | ODC-By 1.0 |
| codeparrot/github-code | 逐仓库许可（数据集卡标注 other） |
| SmolLM Cosmopedia v2 | ODC-By 1.0 |
| 中文维基百科 | CC BY-SA 4.0 |

依赖：PyTorch（BSD-3-Clause）、NumPy（BSD-3-Clause）、HuggingFace tokenizers（Apache-2.0）。`tokenizer/Qwen`、`tokenizer/yi64k`、`tokenizer/Minimind` 按原样分发，再分发或商用前请核对对应上游（Qwen / Yi / MiniMind）的许可。

> 权重许可是作者对发布权重授予的许可；训练语料许可仍约束其原始文本。商用或其他场景使用前，请自行评估上游数据许可与输出风险。完整清单见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)，引用信息见 [`CITATION.cff`](CITATION.cff)。

## 与 MoLA 仓库的关系

- [MoLA](https://github.com/yauntyour/MoLA) 是最初的架构代码仓库；
- 本仓库代码取自 Model-Design 的 V9 研究分支（新增 `final_ffn` / `freeze_final_ffn` 等稳定性选项），并把 MoLA README 合并为 [`docs/architecture.md`](docs/architecture.md)；
- 本仓库只发布代码；权重与 tokenizer 在 <https://huggingface.co/Yauntyours/MetaModel>，实验数据在 <https://huggingface.co/datasets/Yauntyours/MetaModel-Experiments>。
