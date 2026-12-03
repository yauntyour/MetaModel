# 数据与语料

本目录保留**构建脚本、混合 spec 与 manifest**；token 二进制（`*.bin`，本地约 14GB）不随仓库分发。

## V9 10B 语料（发布模型的训练数据）

`mix_v9_code_math_heavy`：10,000,000,000 train tokens + 100,000,000 val tokens，单 epoch、静态配比、文档哈希划分后按 64K-token 块全局洗牌。

| 来源 | 配额 | 上游许可 | 说明 |
| --- | ---: | --- | --- |
| `en_fineweb_edu` | 36.23%（3.623B） | ODC-By 1.0 | FineWeb-Edu 英文 |
| `zh_fineweb_edu` | 30.00%（3.000B） | Apache-2.0 | opencsg chinese-fineweb-edu-v2 |
| `math_finemath` | 12.00%（1.200B） | ODC-By 1.0 | FineMath-4plus |
| `code_github` | 10.00%（1.000B） | 逐仓库许可（other） | codeparrot/github-code |
| `cosmopedia_v2` | 5.97%（597M） | ODC-By 1.0 | SmolLM Cosmopedia v2 |
| `zhwiki` | 5.80%（580M） | CC BY-SA 4.0 | 中文维基 |

打包后的 V9 语料是上述数据的 tokenized derivative，上游许可继续生效；完整归属见仓库根目录 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)。

构建流程：

```bash
# 1) 下载 V9 相对 V7/V8 新增的 parquet 分片
python datasets/cloud_download_v9.py --help

# 2) 按 spec 生成 int32 token 流与 manifest（复用 build_mix_v8.iter_texts）
python datasets/build_mix_v9.py --help
```

相关文件：

- `mix_v9_spec.json`：本地路径变量（`${V7_RAW}` / `${V8_RAW}`）与来源配额；
- `mix_v9_cloud_spec.json`：云端路径版本；
- `mix_v9_10b_onecycle_meta.json`：V9 10B 主运行的数据 manifest（val `bytes_per_token=3.897951171875`，即 BPB 分母）；
- `mix_v9_code_math_heavy_{train,val}.bin`：训练/验证 token 流，**不在仓库中**。

## 本地小缓存（早期预设）

`meta/` 保存早期小规模实验的 manifest（`zhwiki_mini`、`zhwiki_qwen`、`mix_bil3b_minimind`、`mix_bil3b`）；对应 `.bin` 未复制。

## SFT 数据

| 文件 | 作用 |
| --- | --- |
| `prepare_sft_mix.py` | 组合与筛选 SFT 对话 |
| `build_sft_cache.py` | 调用 `sft_data.py` 编码为 `ids/labels` packed npz |
| `sft/identity_*.jsonl`、`sft/identity_*.npz` | identity-only SFT 数据与缓存 |

`identity_*.jsonl` 与 `identity_*.npz` 随实验数据托管在 HuggingFace 数据集仓，不在 GitHub：

```bash
hf download Yauntyours/MetaModel-Experiments --repo-type dataset \
  --include "datasets/sft/*" --local-dir .
```

`sft_mix_v2` 的 train/val 缓存（116,284 / 1,700 对话）保存在云端，未随仓库分发；验证集副本见数据集仓的 `archives/sft_continue79/sft_mix_v2_val.npz`。

## Manifest 格式与 BPB

`train.py` 接受扁平或 `{"presets": {...}}` 包装的 manifest：

```json
{
  "vocab_size": 64000,
  "bins": {"train": "train.bin", "val": "val.bin"},
  "bytes_per_token": {"train": 0.0, "val": 3.897951171875},
  "splits": {"train": {"tokens": 10000000000}, "val": {"tokens": 100000000}},
  "tokenizer": "tokenizer/yi64k/tokenizer.json"
}
```

`bytes_per_token` 是 BPB 的唯一分母口径（UTF-8 字节数 / token 数）；跨 tokenizer 比较只能用它，不能直接比 `val_ce`。
