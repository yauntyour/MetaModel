#!/usr/bin/env python3
"""Build token/label caches for train_sft.py without a training GPU."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sft_data import SFTStats, load_examples, load_tokenizer, pack_examples  # noqa: E402


def build_cache(
    source: Path,
    target: Path,
    tok,
    vocab: int,
    shuffle_seed: int | None,
) -> SFTStats:
    examples, stats = load_examples(source, tok, shuffle_seed)
    ids, labels = pack_examples(examples)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp.npz")
    np.savez(
        tmp,
        ids=ids,
        labels=labels,
        chats=stats.chats,
        max_chat_tokens=stats.max_chat_tokens,
        vocab_size=vocab,
    )
    os.replace(tmp, target)
    print(
        f"wrote {target} | chats {stats.chats:,} | tokens {stats.tokens:,} | "
        f"assistant {stats.assistant_tokens:,}"
    )
    return stats


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--train_file", type=Path, default=ROOT / "datasets/sft/identity_train.jsonl"
    )
    p.add_argument(
        "--val_file", type=Path, default=ROOT / "datasets/sft/identity_val.jsonl"
    )
    p.add_argument(
        "--tokenizer", type=Path, default=ROOT / "tokenizer/yi64k/tokenizer.json"
    )
    p.add_argument(
        "--train_cache", type=Path, default=ROOT / "datasets/sft/identity_train.npz"
    )
    p.add_argument(
        "--val_cache", type=Path, default=ROOT / "datasets/sft/identity_val.npz"
    )
    p.add_argument("--seed", type=int, default=2027)
    args = p.parse_args()
    tok, vocab = load_tokenizer(args.tokenizer)
    build_cache(args.train_file, args.train_cache, tok, vocab, args.seed)
    build_cache(args.val_file, args.val_cache, tok, vocab, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
