"""Build a flat int32 token cache from a local parquet corpus.

This is the minimal rebuild of the (removed) ``prepare_zhwiki.py``.  It keeps
the same cache contract that ``src/train_zhwiki.py`` expects:

    datasets/cache/<preset>_train.bin   int32 flat token stream
    datasets/cache/<preset>_val.bin     int32 flat token stream
    datasets/cache/cache_meta.json      presets.<preset> = {...}

Each document is encoded without special tokens and terminated by a single
``eos`` id, so the model sees explicit document boundaries.

Example:
    python datasets/prepare_cache.py --preset zhwiki_qwen \
        --tokenizer tokenizer/Qwen --max_docs 140000 --val_docs 2000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "datasets" / "cache"
META_PATH = CACHE_DIR / "cache_meta.json"
DEFAULT_PARQUET = Path("D:/models/datasets/zhwiki-20260901/parquet/zhwiki-20260901.parquet")

# 优先用文档结束符；Qwen 是 <|endoftext|>，Minimind 是 </s>。
EOS_CANDIDATES = ("<|endoftext|>", "</s>", "<eos>", "<|im_end|>")


def pick_eos(tok: Tokenizer) -> int:
    for name in EOS_CANDIDATES:
        idx = tok.token_to_id(name)
        if idx is not None:
            return int(idx)
    raise SystemExit("找不到 eos token；请显式传 --eos_id")


def encode_docs(
    parquet: Path,
    tok: Tokenizer,
    eos_id: int,
    max_docs: int,
    min_chars: int,
) -> tuple[list[np.ndarray], int, int]:
    """Return (chunks, total_tokens, total_chars)."""
    tok.no_padding()
    tok.no_truncation()
    chunks: list[np.ndarray] = []
    n_tok = n_char = n_doc = 0
    t0 = time.time()
    pf = pq.ParquetFile(parquet)
    for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
        for text in batch.column("text").to_pylist():
            if text is None or len(text) < min_chars:
                continue
            ids = tok.encode(text, add_special_tokens=False).ids
            if not ids:
                continue
            arr = np.asarray(ids + [eos_id], dtype=np.int32)
            chunks.append(arr)
            n_tok += arr.size
            n_char += len(text)
            n_doc += 1
            if max_docs and n_doc >= max_docs:
                break
        if max_docs and n_doc >= max_docs:
            break
        if n_doc and n_doc % 20000 == 0:
            print(f"  {n_doc:,} docs  {n_tok/1e6:.1f}M tokens  "
                  f"{time.time()-t0:.0f}s", flush=True)
    if not chunks:
        raise SystemExit("没有可用文档")
    print(f"  encoded {n_doc:,} docs  {n_tok/1e6:.2f}M tokens  {n_char/1e6:.1f}M chars  "
          f"{time.time()-t0:.0f}s", flush=True)
    return chunks, n_tok, n_char


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="zhwiki_qwen")
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "Qwen")
    ap.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    ap.add_argument("--max_docs", type=int, default=140_000,
                    help="编码前 N 篇（0 = 全部）")
    ap.add_argument("--val_docs", type=int, default=2_000,
                    help="从尾部切出的验证篇数")
    ap.add_argument("--min_chars", type=int, default=200)
    ap.add_argument("--eos_id", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    train_bin = CACHE_DIR / f"{args.preset}_train.bin"
    val_bin = CACHE_DIR / f"{args.preset}_val.bin"
    if train_bin.exists() and val_bin.exists() and not args.force:
        raise SystemExit(f"{train_bin.name} 已存在；加 --force 覆盖")

    tok = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    vocab_size = max(len(tok.get_vocab()), max(tok.get_vocab().values()) + 1)
    eos_id = args.eos_id if args.eos_id is not None else pick_eos(tok)
    if not (0 <= eos_id < vocab_size):
        raise SystemExit(f"eos_id {eos_id} 越界（vocab {vocab_size}）")

    print(f"[tokenizer] {args.tokenizer}  vocab={vocab_size}  eos={eos_id}")
    print(f"[corpus]    {args.parquet}")
    chunks, n_tok, n_char = encode_docs(
        args.parquet, tok, eos_id, args.max_docs, args.min_chars
    )

    n_val = min(args.val_docs, max(1, len(chunks) // 50))
    train_chunks = chunks[:-n_val]
    val_chunks = chunks[-n_val:]
    train_ids = np.concatenate(train_chunks)
    val_ids = np.concatenate(val_chunks)
    train_ids.tofile(train_bin)
    val_ids.tofile(val_bin)
    # chars_per_token 决定 bits/char 的口径，必须与实际写入的 token 对齐。
    cpt = n_char / int(train_ids.size + val_ids.size)
    print(f"[write] train {train_ids.size:,} / val {val_ids.size:,} tokens  "
          f"chars/token {cpt:.4f}")

    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    presets = meta.setdefault("presets", {})
    tok_path = args.tokenizer.resolve()
    try:
        tok_rel = str(tok_path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        tok_rel = str(tok_path)
    presets[args.preset] = {
        "tokenizer": tok_rel,
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "chars_per_token": round(cpt, 6),
        "docs": {"train": len(train_chunks), "val": len(val_chunks)},
        "bins": {"train": train_bin.name, "val": val_bin.name},
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[meta] {META_PATH}  preset={args.preset}")


if __name__ == "__main__":
    main()
