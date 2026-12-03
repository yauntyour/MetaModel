# Third-party notices

MetaModel V9 code and model weights are Copyright 2026 Yauntyours and licensed
under Apache-2.0 (see `LICENSE`). The experiment archive is licensed under
CC BY 4.0. The following third-party components and training data sources are
attributed below; their own licenses continue to apply to them.

## Runtime dependencies

| Component | License |
| --- | --- |
| PyTorch | BSD-3-Clause |
| NumPy | BSD-3-Clause |
| HuggingFace `tokenizers` | Apache-2.0 |
| HuggingFace `huggingface_hub` / `hf` CLI (optional) | Apache-2.0 |

## Tokenizers

| Path | Upstream | License note |
| --- | --- | --- |
| `tokenizer/yi64k` | Yi tokenizer family (01-ai/Yi) | Apache-2.0 |
| `tokenizer/Qwen` | Qwen tokenizer family | Upstream Qwen license (Qwen2.5 is Apache-2.0; early Qwen releases use the Tongyi Qianwen license) |
| `tokenizer/Minimind` | jingyaogong/minimind | Apache-2.0 |

These files are redistributed as-is for reproducibility. Verify the upstream
terms before redistributing them separately or using them commercially.

## Training data

| Source | Upstream license |
| --- | --- |
| FineWeb-Edu (HuggingFaceFW/fineweb-edu) | ODC-By 1.0 |
| chinese-fineweb-edu-v2 (opencsg) | Apache-2.0 |
| FineMath-4plus (HuggingFaceTB/finemath) | ODC-By 1.0 |
| github-code (codeparrot/github-code) | Per-file licenses; the dataset card marks the dataset as "other" |
| SmolLM Cosmopedia v2 (HuggingFaceTB/smollm-corpus) | ODC-By 1.0 |
| Chinese Wikipedia (zhwiki export) | CC BY-SA 4.0 |

The V9 corpus is a tokenized derivative of these sources. The model weights
are released by the author under Apache-2.0, but upstream data licenses still
govern the original text. Evaluate upstream terms and output risks before
commercial use.
