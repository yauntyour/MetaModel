#!/usr/bin/env python3
"""Assemble mix_v8 on the cloud host (numpy only, no torch/pyarrow).

Inputs live next to this script's --root:
    mix_bil3b_train_shuf.bin / mix_bil3b_val.bin   v7 corpus (already shuffled)
    _v8delta/zhwiki_{train,val}.bin                 new zhwiki slice
    _v8delta/identity_sft_{train,val}.bin           chat-formatted identity slice
    _v8delta/stats.json                             token/char counts of the deltas

Output:
    mix_v8_train.bin   base + deltas, 1M-token blocks shuffled with --seed
    mix_v8_val.bin     concatenated validation splits
    mix_v8_meta.json   composition and token counts
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def n_tokens(path: Path) -> int:
    size = path.stat().st_size
    if size % 4:
        raise SystemExit(f"{path}: size {size} is not a multiple of 4")
    return size // 4


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "yauntyours/MetaModel/dataset")
    ap.add_argument("--base_train", default="mix_bil3b_train_shuf.bin")
    ap.add_argument("--base_val", default="mix_bil3b_val.bin")
    ap.add_argument("--delta_dir", default="_v8delta")
    ap.add_argument("--delta_train", nargs="+", default=["zhwiki_train.bin", "identity_sft_train.bin"])
    ap.add_argument("--delta_val", nargs="+", default=["zhwiki_val.bin", "identity_sft_val.bin"])
    ap.add_argument("--out_train", default="mix_v8_train.bin")
    ap.add_argument("--out_val", default="mix_v8_val.bin")
    ap.add_argument("--meta", default="mix_v8_meta.json")
    ap.add_argument("--block", type=int, default=1 << 20)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--md5", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    delta = root / args.delta_dir
    train_inputs = [root / args.base_train] + [delta / n for n in args.delta_train]
    val_inputs = [root / args.base_val] + [delta / n for n in args.delta_val]
    for path in train_inputs + val_inputs:
        if not path.exists():
            raise SystemExit(f"missing input: {path}")

    counts = [n_tokens(p) for p in train_inputs]
    log("inputs: " + ", ".join(f"{p.name}={n:,}" for p, n in zip(train_inputs, counts)))

    blocks: list[tuple[int, int, int]] = []
    for i, n in enumerate(counts):
        for start in range(0, n, args.block):
            blocks.append((i, start, min(args.block, n - start)))
    total = sum(b[2] for b in blocks)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(blocks))
    log(f"assemble: {len(blocks):,} blocks -> {total:,} tokens")

    srcs = [np.memmap(p, dtype=np.int32, mode="r") for p in train_inputs]
    out = root / args.out_train
    dst = np.memmap(out, dtype=np.int32, mode="w+", shape=(total,))
    pos = 0
    t0 = time.time()
    for k, bi in enumerate(order):
        i, start, length = blocks[int(bi)]
        dst[pos : pos + length] = srcs[i][start : start + length]
        pos += length
        if (k + 1) % 50000 == 0:
            log(f"  {k+1:,}/{len(blocks):,} blocks  {pos/1e9:.2f}B  {time.time()-t0:.0f}s")
    dst.flush()
    del dst, srcs
    log(f"wrote {out.name}: {out.stat().st_size/1e9:.2f} GB")

    val_out = root / args.out_val
    with open(val_out, "wb") as w:
        for p in val_inputs:
            with open(p, "rb") as fh:
                shutil.copyfileobj(fh, w, length=1 << 24)
    val_tokens = n_tokens(val_out)
    log(f"wrote {val_out.name}: {val_tokens:,} tokens ({val_out.stat().st_size/1e6:.0f} MB)")

    stats = {}
    stats_path = delta / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    meta = {
        "dtype": "int32",
        "preset": "mix_v8",
        "tokenizer": "tokenizer/yi64k",
        "vocab_size": 64000,
        "special_ids": {"<|endoftext|>": 2, "<|im_start|>": 6, "<|im_end|>": 7},
        "format": "mix",
        "composition": "v7 corpus (all four sources, full files) + zhwiki + identity SFT",
        "block_tokens": args.block,
        "shuffle_seed": args.seed,
        "train": {
            "tokens": total,
            "inputs": [{"name": p.name, "tokens": n} for p, n in zip(train_inputs, counts)],
        },
        "val": {
            "tokens": val_tokens,
            "inputs": [{"name": p.name, "tokens": n_tokens(p)} for p in val_inputs],
        },
        "delta_stats": stats,
        "bins": {"train": out.name, "val": val_out.name},
    }
    if args.md5:
        log("md5 ...")
        meta["md5"] = {"train": md5(out), "val": md5(val_out)}
    meta_path = root / args.meta
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"wrote {meta_path.name}")


if __name__ == "__main__":
    main()