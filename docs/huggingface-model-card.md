---
language:
- zh
- en
library_name: pytorch
pipeline_tag: text-generation
license: apache-2.0
tags:
- mola
- mixture-of-experts
- mixture-of-layers
- sparse-routing
- metamodel
- small-language-model
---

# MetaModel V9（MoLA）

MetaModel 是 **MoLA（Mixture of Layer/Active）** 架构的 V9 发布版本：一个 58.9M 参数、在 10B token 中英代码数学混合语料上训练的 Decoder-only 语言模型。MoA 在 FFN 的 up/down 两个阶段做 token 级 top-k 稀疏激活，LayerRouter 以序列为单位学习 decoder 层的执行排列（每层仍执行一次，不是跳层）。

- **代码与训练说明**：<https://github.com/yauntyour/MetaModel>
- **实验数据与原始指标**：<https://huggingface.co/datasets/Yauntyours/MetaModel-Experiments>
- **架构文档**：<https://github.com/yauntyour/MetaModel/blob/main/docs/architecture.md>

> 这不是 Transformers 兼容模型。加载需要 GitHub 仓库中的 `model.py`，权重是自定义 PyTorch checkpoint。

## 模型配置

| 项 | 值 |
| --- | --- |
| 布局 | `S + R[4] + S + R[4] + S + R[4] + S`（4 anchor，3 routed block） |
| d_model / heads / layers | 240 / 8 / 13 |
| MoA | E=8，up/down 各 top-2，SwiGLU，`H=480`，`moe_ratio=2` |
| 层路由 | 序列级 Gumbel-Softmax 排列（推理 argmax），每层执行一次 |
| 词表 / 上下文 | 64,000（`tokenizer/yi64k`）/ 训练 2048 |
| 物理参数 | 58,883,203 |
| 每 token 激活 | 16,473,600 |

## 权重文件

| 文件 | 用途 | 验证指标 |
| --- | --- | --- |
| `v9_base_best_79k.pt` | 预训练基座最佳点 | val loss 3.1823 / CE 3.1359 / **BPB 1.1607** @ step 79,000 |
| `v9_base_final_10b.pt` | 预训练 10B 最终 | val loss 3.2637 / CE 3.2190 / BPB 1.1914 @ 续训 step 34,089 |
| `v9_sft_best.pt` | SFT 对话模型（推荐） | val CE **2.8480** / loss 2.9327 @ step 900 |
| `v9_sft_final.pt` | SFT final-init 对照 | val CE 3.0831 / loss 3.1748 @ step 998 |

SHA256 见 [`SHA256SUMS`](https://huggingface.co/Yauntyours/MetaModel/blob/main/SHA256SUMS)，完整配置与来源见 [`MANIFEST.json`](https://huggingface.co/Yauntyours/MetaModel/blob/main/MANIFEST.json)。

## 训练概况

- **预训练**：10B token 静态混合（en_fineweb_edu 36.23%、zh_fineweb_edu 30%、math_finemath 12%、code_github 10%、cosmopedia_v2 5.97%、zhwiki 5.80%），64K-token 块全局洗牌，单 epoch。
- **主运行**：3×L20，98,304 tok/step，OneCycle 3e-4 → 3e-6，AdEMAMix `alpha=4`，seq 2048。最佳点在 79k 步；之后指标单调变差。
- **续训**：从 79k best 以余弦 5.65e-5 → 3e-6、`z_loss=2e-6` 续训 34,089 步补齐 10B。
- **SFT**：assistant-only label，116,284 对话 / 16.33M token，seq 1024，2 epochs，lr 1e-5 → 1e-6。

## 使用

```bash
git clone https://github.com/yauntyour/MetaModel
cd MetaModel
pip install torch numpy tokenizers

# 下载本仓库权重与清单
hf download Yauntyours/MetaModel --include "*.pt" "MANIFEST.json" "SHA256SUMS" --local-dir weights
hf download Yauntyours/MetaModel --include "tokenizer/*" --local-dir .

# 单轮续写
python run.py --ckpt weights/v9_base_best_79k.pt --tokenizer tokenizer/yi64k \
  --prompt "人工智能是" --max_new_tokens 64

# SFT 对话
python chat.py --model weights/v9_sft_best.pt --tokenizer tokenizer/yi64k/tokenizer.json
```

特殊 token：`<|im_start|>=6`、`<|im_end|>=7`、`<|endoftext|>=2`（仅适用于 `tokenizer/yi64k`）。

## 限制

- 预训练基座会复读；SFT 能识别对话格式，但 59M 参数下仍欠拟合，不适合生产对话。
- 没有 KV cache，每生成一个 token 重算整个上下文。
- 层路由只决定顺序，每个样本仍执行全部 13 层。
- `E²` / `(N!)^R` 是跨样本容量上界，不是参数量，不应用于 tok/param 或显存换算。

## 许可

- 代码与权重：**Apache-2.0**，Copyright 2026 Yauntyours。见 [LICENSE](https://github.com/yauntyour/MetaModel/blob/main/LICENSE)。
- 训练数据遵循上游许可：FineWeb-Edu / FineMath-4plus / SmolLM Cosmopedia v2 为 ODC-By 1.0；chinese-fineweb-edu-v2 为 Apache-2.0；codeparrot/github-code 为逐仓库许可（other）；中文维基为 CC BY-SA 4.0。
- 权重许可是作者对发布权重授予的许可，上游语料许可仍约束原始文本；商用前请自行评估。完整归属见 [THIRD_PARTY_NOTICES.md](https://github.com/yauntyour/MetaModel/blob/main/THIRD_PARTY_NOTICES.md)。

## 引用

```bibtex
@misc{metamodel_v9_2026,
  title  = {MetaModel V9: MoLA (Mixture of Layer/Active)},
  author = {Yauntyours},
  year   = {2026},
  url    = {https://github.com/yauntyour/MetaModel}
}
```
