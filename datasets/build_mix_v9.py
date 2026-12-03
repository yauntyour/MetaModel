#!/usr/bin/env python3
"""Build a quota-exact static V9 corpus from V7/V8 source pools."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from build_mix_v8 import iter_texts

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = ROOT / "datasets" / "mix_v9_spec.json"
DEFAULT_TOKENIZER = ROOT / "tokenizer" / "yi64k" / "tokenizer.json"
EOS = 2


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def expand_path(value: str) -> Path:
    value = re.sub(
        r"\$\{([^}]+)\}",
        lambda match: os.environ.get(match.group(1), match.group(0)),
        value,
    )
    return Path(os.path.expandvars(value)).expanduser()


def allocate_exact(total: int, weights: list[float]) -> list[int]:
    if total < 0 or any(weight < 0 for weight in weights):
        raise ValueError("total and weights must be nonnegative")
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError("weights must have a positive sum")
    raw = [total * weight / weight_sum for weight in weights]
    quotas = [math.floor(value) for value in raw]
    remainder = total - sum(quotas)
    order = sorted(
        range(len(raw)),
        key=lambda index: (raw[index] - quotas[index], -index),
        reverse=True,
    )
    for index in order[:remainder]:
        quotas[index] += 1
    return quotas


def resolve_sources(spec: dict, variant: str, target_tokens: int) -> list[dict]:
    variants = spec.get("proxy_variants", {})
    if variant not in variants:
        raise ValueError(f"unknown variant {variant!r}; choose from {sorted(variants)}")
    overrides = variants[variant]
    sources = []
    for source in spec["sources"]:
        item = dict(source)
        item["quota_pct"] = float(overrides.get(item["name"], item["quota_pct"]))
        sources.append(item)
    if abs(sum(source["quota_pct"] for source in sources) - 100.0) > 1e-6:
        raise ValueError(f"variant {variant!r} quotas do not sum to 100%")
    quotas = allocate_exact(
        target_tokens, [source["quota_pct"] for source in sources]
    )
    for source, quota in zip(sources, quotas):
        source["quota_train_tokens"] = quota
    return sources


def n_tokens(path: Path) -> int:
    size = path.stat().st_size
    if size % 4:
        raise ValueError(f"{path}: byte size is not divisible by 4")
    return size // 4


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def document_is_val(text: str, val_permille: int) -> bool:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % 1000 < val_permille


def input_pools(source: dict) -> list[dict]:
    return source.get("inputs", [source])


def pool_paths(pool: dict) -> list[Path]:
    if pool.get("kind") == "tokens":
        return [expand_path(pool["train_bin"]), expand_path(pool["val_bin"])]
    return [expand_path(path) for path in pool["files"]]


def tokenize_source(
    source: dict,
    tokenizer: Tokenizer,
    work_dir: Path,
    train_quota: int,
    val_quota: int,
    val_fraction: float,
    batch_size: int,
    max_docs: int,
) -> dict:
    name = source["name"]
    train_path = work_dir / f"{name}_all_train.bin"
    val_path = work_dir / f"{name}_all_val.bin"
    val_permille = max(1, round(val_fraction * 1000))
    docs = skipped = train_tokens = val_tokens = 0
    train_chars = val_chars = 0.0
    started = time.time()
    all_paths: list[Path] = []

    with train_path.open("wb") as train_handle, val_path.open("wb") as val_handle:
        stop = False
        for pool in input_pools(source):
            all_paths.extend(pool_paths(pool))
            if pool.get("kind") == "tokens":
                train_data = np.memmap(
                    expand_path(pool["train_bin"]), dtype=np.int32, mode="r"
                )
                val_data = np.memmap(
                    expand_path(pool["val_bin"]), dtype=np.int32, mode="r"
                )
                train_start = int(pool.get("train_start", 0))
                train_end = int(pool.get("train_end", train_data.size))
                val_start = int(pool.get("val_start", 0))
                val_end = int(pool.get("val_end", val_data.size))
                train_slice = train_data[train_start:train_end]
                val_slice = val_data[val_start:val_end]
                train_slice.tofile(train_handle)
                val_slice.tofile(val_handle)
                train_tokens += train_slice.size
                val_tokens += val_slice.size
                chars_per_token = float(pool.get("chars_per_token", 0.0))
                train_chars += train_slice.size * chars_per_token
                val_chars += val_slice.size * chars_per_token
                del train_slice, val_slice, train_data, val_data
            else:
                resolved_pool = dict(pool)
                resolved_pool["files"] = [
                    str(expand_path(path)) for path in pool["files"]
                ]
                min_chars = pool.get("min_chars", source.get("min_chars", 0))
                for texts in iter_texts(resolved_pool, batch_size):
                    keep = []
                    for text in texts:
                        if max_docs and docs >= max_docs:
                            stop = True
                            break
                        if text is None or len(text) < min_chars:
                            skipped += 1
                            continue
                        keep.append(text)
                        docs += 1
                    if keep:
                        encodings = tokenizer.encode_batch(keep, add_special_tokens=False)
                        for text, encoding in zip(keep, encodings):
                            ids = encoding.ids
                            if not ids:
                                skipped += 1
                                continue
                            array = np.asarray(ids + [EOS], dtype=np.int32)
                            if document_is_val(text, val_permille):
                                val_handle.write(array.tobytes())
                                val_tokens += array.size
                                val_chars += len(text)
                            else:
                                train_handle.write(array.tobytes())
                                train_tokens += array.size
                                train_chars += len(text)
                            if train_tokens >= train_quota and val_tokens >= val_quota:
                                stop = True
                                break
                    if stop or (max_docs and docs >= max_docs):
                        break
            if stop or (train_tokens >= train_quota and val_tokens >= val_quota):
                break

    available_train = n_tokens(train_path)
    available_val = n_tokens(val_path)
    log(
        f"  {name}: train {available_train:,}/{train_quota:,} "
        f"val {available_val:,}/{val_quota:,} docs {docs:,} "
        f"elapsed {time.time() - started:.0f}s"
    )
    return {
        "name": name,
        "kind": source["kind"],
        "origins": source.get("origins", []),
        "files": [str(path) for path in all_paths],
        "quota_train_tokens": train_quota,
        "quota_val_tokens": val_quota,
        "available_train_tokens": available_train,
        "available_val_tokens": available_val,
        "train_bin": str(train_path),
        "val_bin": str(val_path),
        "docs": docs,
        "skipped": skipped,
        "train_chars": train_chars,
        "val_chars": val_chars,
    }


def sample_blocks(
    source_path: Path,
    output_path: Path,
    quota: int,
    block_tokens: int,
    seed: int,
    allow_repeat: bool,
) -> tuple[int, int]:
    available = n_tokens(source_path)
    if quota == 0:
        output_path.write_bytes(b"")
        return 0, 0
    if available == 0:
        raise ValueError(f"{source_path.name}: source contains no tokens")
    if available < quota and not allow_repeat:
        raise ValueError(
            f"{source_path.name}: needs {quota:,} unique tokens, has {available:,}; "
            "add expansion shards or explicitly use --allow-repeat"
        )

    blocks = [
        (start, min(block_tokens, available - start))
        for start in range(0, available, block_tokens)
    ]
    rng = np.random.default_rng(seed)
    rng.shuffle(blocks)
    source = np.memmap(source_path, dtype=np.int32, mode="r")
    output = np.memmap(output_path, dtype=np.int32, mode="w+", shape=(quota,))
    written = 0
    unique_used = 0
    repeated = 0
    index = 0
    while written < quota:
        if index < len(blocks):
            start, length = blocks[index]
            repeated_flag = False
        else:
            cycle, position = divmod(index - len(blocks), len(blocks))
            start, length = blocks[position]
            offset = (cycle * 997) % max(length, 1)
            start += offset
            length -= offset
            repeated_flag = True
        take = min(length, quota - written)
        output[written : written + take] = source[start : start + take]
        written += take
        if repeated_flag:
            repeated += take
        else:
            unique_used += take
        index += 1
    output.flush()
    del output, source
    return unique_used, repeated


def shuffle_files(
    inputs: list[Path],
    output_path: Path,
    block_tokens: int,
    seed: int,
) -> int:
    counts = [n_tokens(path) for path in inputs]
    active_inputs = [path for path, count in zip(inputs, counts) if count > 0]
    active_counts = [count for count in counts if count > 0]
    blocks = [
        (source_index, start, min(block_tokens, count - start))
        for source_index, count in enumerate(active_counts)
        for start in range(0, count, block_tokens)
    ]
    rng = np.random.default_rng(seed)
    rng.shuffle(blocks)
    total = sum(counts)
    if total == 0:
        output_path.write_bytes(b"")
        return 0
    sources = [np.memmap(path, dtype=np.int32, mode="r") for path in active_inputs]
    output = np.memmap(output_path, dtype=np.int32, mode="w+", shape=(total,))
    position = 0
    for source_index, start, length in blocks:
        output[position : position + length] = sources[source_index][start : start + length]
        position += length
    output.flush()
    del output, sources
    return total


def preflight(spec: dict, sources: list[dict], tokenizer_path: Path) -> list[str]:
    problems = []
    if not tokenizer_path.is_file():
        problems.append(f"missing tokenizer: {tokenizer_path}")
    for source in sources:
        for pool in input_pools(source):
            for path in pool_paths(pool):
                if not path.is_file():
                    problems.append(f"missing {source['name']} input: {path}")
    return problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--target-tokens", type=int, default=0, help="0 -> spec target")
    parser.add_argument("--val-fraction", type=float, default=-1.0)
    parser.add_argument("--block-tokens", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-docs-per-source", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "datasets" / "cache")
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--preset", default="")
    parser.add_argument("--only", default="")
    parser.add_argument("--allow-repeat", action="store_true")
    parser.add_argument(
        "--allow-missing-files",
        action="store_true",
        help="skip absent shards; useful for proxy builds before V9 expansion downloads",
    )
    parser.add_argument("--keep-tmp", action="store_true")
    parser.add_argument("--md5", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    target_tokens = args.target_tokens or int(spec["target_train_tokens"])
    val_fraction = (
        float(spec["val_fraction"]) if args.val_fraction < 0 else args.val_fraction
    )
    block_tokens = args.block_tokens or int(spec["block_tokens"])
    if target_tokens < 1 or not (0 < val_fraction < 1) or block_tokens < 1:
        raise SystemExit("invalid token budget, validation fraction or block size")
    try:
        sources = resolve_sources(spec, args.variant, target_tokens)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    only = {name.strip() for name in args.only.split(",") if name.strip()}
    if only:
        unknown = only - {source["name"] for source in sources}
        if unknown:
            raise SystemExit(f"unknown --only sources: {sorted(unknown)}")
        sources = [source for source in sources if source["name"] in only]
        selected_pct = sum(source["quota_pct"] for source in sources)
        for source in sources:
            source["quota_pct"] = source["quota_pct"] / selected_pct * 100.0
        quotas = allocate_exact(
            target_tokens, [source["quota_pct"] for source in sources]
        )
        for source, quota in zip(sources, quotas):
            source["quota_train_tokens"] = quota
    if not sources:
        raise SystemExit("no sources selected")

    val_target = round(target_tokens * val_fraction)
    val_quotas = allocate_exact(
        val_target, [source["quota_train_tokens"] for source in sources]
    )
    for source, quota in zip(sources, val_quotas):
        source["quota_val_tokens"] = quota

    preset = args.preset or f"{spec['preset']}_{args.variant}"
    if target_tokens != int(spec["target_train_tokens"]):
        preset += f"_{target_tokens // 1_000_000}m"
    out_dir = args.out_dir.resolve()
    work_dir = (
        args.work_dir.resolve()
        if args.work_dir
        else out_dir / f"_{preset}_src"
    )
    train_out = out_dir / f"{preset}_train.bin"
    val_out = out_dir / f"{preset}_val.bin"
    meta_out = out_dir / f"{preset}_meta.json"
    val_sources_dir = out_dir / f"{preset}_val_sources"
    stage_dir = out_dir / f".{preset}_staging"
    staged_train = stage_dir / "train.bin"
    staged_val = stage_dir / "val.bin"
    staged_meta = stage_dir / "meta.json"
    staged_val_sources = stage_dir / "val_sources"

    problems = preflight(spec, sources, args.tokenizer)
    log(
        f"variant={args.variant} train={target_tokens:,} val={val_target:,} "
        f"block={block_tokens:,} sources={len(sources)}"
    )
    for source in sources:
        log(
            f"  {source['name']}: {source['quota_pct']:.3f}% "
            f"train={source['quota_train_tokens']:,} val={source['quota_val_tokens']:,}"
        )
    if problems:
        for problem in problems:
            log(f"{'WARNING' if args.allow_missing_files else 'ERROR'} {problem}")
        if not args.allow_missing_files or not args.tokenizer.is_file():
            log("set V7_RAW/V8_RAW and download the V9 expansion shards before building")
            return 1
        for source in sources:
            if "inputs" in source:
                kept_pools = [
                    pool
                    for pool in source["inputs"]
                    if all(path.is_file() for path in pool_paths(pool))
                ]
                source["inputs"] = kept_pools
                if not kept_pools:
                    raise SystemExit(f"no available inputs for source {source['name']}")
            else:
                source["files"] = [
                    raw_path
                    for raw_path in source["files"]
                    if expand_path(raw_path).is_file()
                ]
                if not source["files"]:
                    raise SystemExit(f"no available files for source {source['name']}")
        log("continuing with available shards only")
    if args.dry_run:
        log("preflight passed; no files written")
        return 0
    for path in (train_out, val_out, meta_out, val_sources_dir, stage_dir):
        if path.exists():
            raise SystemExit(f"output exists: {path}; choose a new --preset/--out-dir")
    if work_dir.exists():
        raise SystemExit(f"work directory exists: {work_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True)
    stage_dir.mkdir(parents=True)

    stats = []
    try:
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        for index, source in enumerate(sources):
            log(f"tokenize [{index + 1}/{len(sources)}] {source['name']}")
            stat = tokenize_source(
                source,
                tokenizer,
                work_dir,
                source["quota_train_tokens"],
                source["quota_val_tokens"],
                val_fraction,
                args.batch_size,
                args.max_docs_per_source,
            )
            train_unique, train_repeated = sample_blocks(
                Path(stat["train_bin"]),
                work_dir / f"{source['name']}_train.bin",
                source["quota_train_tokens"],
                block_tokens,
                args.seed + index * 2,
                args.allow_repeat,
            )
            val_unique, val_repeated = sample_blocks(
                Path(stat["val_bin"]),
                work_dir / f"{source['name']}_val.bin",
                source["quota_val_tokens"],
                block_tokens,
                args.seed + index * 2 + 1,
                args.allow_repeat,
            )
            stat.update(
                {
                    "sampled_train_bin": str(work_dir / f"{source['name']}_train.bin"),
                    "sampled_val_bin": str(work_dir / f"{source['name']}_val.bin"),
                    "unique_train_tokens": train_unique,
                    "repeated_train_tokens": train_repeated,
                    "unique_val_tokens": val_unique,
                    "repeated_val_tokens": val_repeated,
                }
            )
            Path(stat["train_bin"]).unlink()
            Path(stat["val_bin"]).unlink()
            stats.append(stat)

        log("shuffle train blocks")
        total_train = shuffle_files(
            [Path(stat["sampled_train_bin"]) for stat in stats],
            staged_train,
            block_tokens,
            args.seed,
        )
        log("shuffle validation blocks")
        total_val = shuffle_files(
            [Path(stat["sampled_val_bin"]) for stat in stats],
            staged_val,
            block_tokens,
            args.seed + 1,
        )
        staged_val_sources.mkdir(parents=True)
        for stat in stats:
            staged = staged_val_sources / f"{stat['name']}.bin"
            shutil.copyfile(stat["sampled_val_bin"], staged)
            stat["retained_val_bin"] = str(
                val_sources_dir / f"{stat['name']}.bin"
            )
        if total_train != target_tokens or total_val != val_target:
            raise RuntimeError(
                f"quota mismatch: train={total_train:,}/{target_tokens:,}, "
                f"val={total_val:,}/{val_target:,}"
            )

        estimated_chars = 0.0
        for stat in stats:
            train_ratio = (
                stat["quota_train_tokens"] / stat["available_train_tokens"]
                if stat["available_train_tokens"]
                else 0.0
            )
            val_ratio = (
                stat["quota_val_tokens"] / stat["available_val_tokens"]
                if stat["available_val_tokens"]
                else 0.0
            )
            estimated_chars += (
                stat["train_chars"] * train_ratio
                + stat["val_chars"] * val_ratio
            )
        for stat in stats:
            for key in (
                "train_bin",
                "val_bin",
                "sampled_train_bin",
                "sampled_val_bin",
            ):
                stat.pop(key, None)
        meta = {
            "dtype": "int32",
            "preset": preset,
            "variant": args.variant,
            "tokenizer": str(args.tokenizer),
            "vocab_size": int(spec["vocab_size"]),
            "special_ids": spec["special_ids"],
            "format": "mix",
            "methodology": spec["methodology"],
            "target_train_tokens": target_tokens,
            "val_fraction": val_fraction,
            "block_tokens": block_tokens,
            "shuffle_seed": args.seed,
            "allow_repeat": args.allow_repeat,
            "allow_missing_files": args.allow_missing_files,
            "composition": "V7-Base + V8-Base source pools with V9 expansion shards",
            "sources": stats,
            "splits": {
                "train": {"tokens": total_train},
                "val": {"tokens": total_val},
            },
            "chars": round(estimated_chars),
            "chars_per_token": round(
                estimated_chars / (total_train + total_val), 6
            ),
            "chars_per_token_estimated": True,
            "val_source_bins": {
                stat["name"]: str(stat["retained_val_bin"]) for stat in stats
            },
            "bins": {"train": train_out.name, "val": val_out.name},
        }
        if args.md5:
            log("compute md5")
            meta["md5"] = {"train": md5(staged_train), "val": md5(staged_val)}
        staged_meta.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        published: list[Path] = []
        try:
            for source, destination in (
                (staged_train, train_out),
                (staged_val, val_out),
                (staged_val_sources, val_sources_dir),
                (staged_meta, meta_out),
            ):
                os.replace(source, destination)
                published.append(destination)
        except Exception:
            for path in reversed(published):
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
            raise
        log(
            f"wrote {train_out.name} {total_train:,} tokens, "
            f"{val_out.name} {total_val:,} tokens, {meta_out.name}"
        )
    finally:
        if not args.keep_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)
        shutil.rmtree(stage_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
