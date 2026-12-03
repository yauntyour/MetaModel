# SFT 数据

本目录的 identity SFT 数据（`identity_*.jsonl`、`identity_*.npz`）与实验归档一起托管在 HuggingFace 数据集仓，不在 GitHub 仓库中：

```bash
hf download Yauntyours/MetaModel-Experiments --repo-type dataset \
  --include "datasets/sft/*" --local-dir .
```

`sft_mix_v2` 的 train/val packed 缓存较大，未公开分发；验证集副本在数据集仓的 `archives/sft_continue79/sft_mix_v2_val.npz`。构建方式见上级 [`datasets/README.md`](../README.md) 的「SFT 数据」一节。
