---
language:
- zh
- en
license: cc-by-4.0
tags:
- mola
- mixture-of-experts
- language-model
- experiment-archive
---

# MetaModel-Experiments

MetaModel V9（MoLA）的实验归档：预训练/SFT 的原始日志与指标、60 项支线对照实验的报告与逐 run metrics、容量与路由分析。

- **模型权重 / tokenizer**：<https://huggingface.co/Yauntyours/MetaModel>
- **代码与训练脚本**：<https://github.com/yauntyour/MetaModel>

## 目录

| 路径 | 内容 |
| --- | --- |
| `analysis/branch_report/` | 60 项云端对照实验报告、原始 `*_metrics.jsonl`、results/aggregate CSV、三张图 |
| `analysis/cloud_snapshots/` | 2026-11-26 云端主运行与支线作业快照 |
| `analysis/plot_pretrain_continue.py`、`*.png` | V9 0→10B 拼接曲线、续训放大、SFT 初始化对比 |
| `analysis/verify_equivalent_capacity.py` | MoLA 等效容量独立验证 |
| `analysis/route_pair_stats.*` | 真实 token 上的 MoA 路由熵、有效专家数与专家对覆盖 |
| `archives/v9_bpb_d240_n13_10b/` | V9 10B 主运行：job、stdout、grad、compressed metrics |
| `archives/v9_continue79/` | 79k→10B 续训：stdout、grad、compressed metrics |
| `archives/sft_continue79/` | 两轮 SFT：metrics、验证缓存、云端 model.py 副本 |
| `archives/v9_sft_mix_v2_79k/` | 更早的 SFT-v2 run 指标 |
| `archives/_invalid_sft_label_shift_79k/` | 无效实验（label 错位），仅作溯源，勿引用结果 |
| `datasets/` | V9 混合 spec、数据 manifest、SFT identity 数据样本 |

## 重要指标

| 阶段 | 指标 |
| --- | --- |
| V9 10B 主运行最佳（79k） | val loss 3.1823 / CE 3.1359 / BPB 1.1607 |
| 续训最终（10B） | val loss 3.2637 / CE 3.2190 / BPB 1.1914 |
| SFT best（step 900） | val CE 2.8480 / loss 2.9327 |
| SFT final-init 对照 | val CE 3.0831 / loss 3.1748 |
| 支线 60 runs | 333,616 步 / 10.932B tokens；S/M/L 三规模、2 seeds |

## 说明

- 3 个作业 JSON 中的云端 `TC_TOKEN` 已脱敏为 `<redacted>`。
- 超过 50MB 的 metrics 以 `gzip -9` 保存为 `*.jsonl.gz`。
- `val_loss = CE + aux`；`BPB = CE / ln(2) / bytes_per_token`，V9 验证集 `bytes_per_token=3.897951171875`。
- 部分分析脚本中的路径仍指向原训练主机，运行前请调整。
- `branch_report` 的 60 个 run 使用 **V8 及更早的单栈 MoLA**（无 anchor/R 块/线性注意力）与独立的 Dense/MoE 对照，不是 V9 的 `S + R[3] + ...` 架构；只能作机制方向与量级参考。`total-matched` 只匹配存储参数，不匹配每 token 计算，计算对齐请用 `active-matched`。
- 权重文件不在此仓库，见模型仓库：<https://huggingface.co/Yauntyours/MetaModel>。

## 许可与归属

实验归档中的日志、指标、报告与图表以 **CC BY 4.0** 发布，Copyright 2026 Yauntyours，见 [`LICENSE`](https://huggingface.co/datasets/Yauntyours/MetaModel-Experiments/blob/main/LICENSE)。

上游训练数据许可：

| 数据源 | 上游许可 |
| --- | --- |
| FineWeb-Edu | ODC-By 1.0 |
| chinese-fineweb-edu-v2 | Apache-2.0 |
| FineMath-4plus | ODC-By 1.0 |
| codeparrot/github-code | 逐仓库许可（other） |
| SmolLM Cosmopedia v2 | ODC-By 1.0 |
| 中文维基百科 | CC BY-SA 4.0 |

本仓库中的作业配置与代码副本（`configs/`、`archives/sft_continue79/cloud_src/model.py`）仅作实验溯源，代码许可为 Apache-2.0（主仓库）。完整第三方归属见 `THIRD_PARTY_NOTICES.md`。

## 引用

```bibtex
@misc{metamodel_v9_2026,
  title  = {MetaModel V9: MoLA (Mixture of Layer/Active)},
  author = {Yauntyours},
  year   = {2026},
  url    = {https://github.com/yauntyour/MetaModel}
}
```
