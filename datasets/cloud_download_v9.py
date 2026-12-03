#!/usr/bin/env python3
"""Download only the extra V9 shards required by mix_v9_spec.json."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
from pathlib import Path

BASE = "https://hf-mirror.com/datasets/{repo}/resolve/main/{path}"
FILES = [
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/007_00000.parquet", "en_007.parquet"),
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/008_00000.parquet", "en_008.parquet"),
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/009_00000.parquet", "en_009.parquet"),
    ("opencsg/chinese-fineweb-edu-v2", "data/00004.parquet", "zh_00004.parquet"),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00006-of-00064.parquet", "math_00006.parquet"),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00007-of-00064.parquet", "math_00007.parquet"),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00008-of-00064.parquet", "math_00008.parquet"),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00009-of-00064.parquet", "math_00009.parquet"),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00010-of-00064.parquet", "math_00010.parquet"),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00011-of-00064.parquet", "math_00011.parquet"),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00012-of-00064.parquet", "math_00012.parquet"),
    ("codeparrot/github-code", "data/train-00004-of-01126.parquet", "gh_00004.parquet"),
    ("codeparrot/github-code", "data/train-00005-of-01126.parquet", "gh_00005.parquet"),
    ("codeparrot/github-code", "data/train-00006-of-01126.parquet", "gh_00006.parquet"),
    ("codeparrot/github-code", "data/train-00007-of-01126.parquet", "gh_00007.parquet"),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00001-of-00104.parquet", "cosmo_00001.parquet"),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00002-of-00104.parquet", "cosmo_00002.parquet"),
]


def valid_parquet(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 12:
        return False
    with path.open("rb") as handle:
        if handle.read(4) != b"PAR1":
            return False
        handle.seek(-4, 2)
        if handle.read(4) != b"PAR1":
            return False
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return False
    try:
        pq.ParquetFile(path).metadata
    except Exception:
        return False
    return True


def fetch(item: tuple[str, str, str], out: Path) -> tuple[str, bool, str]:
    repo, remote, name = item
    destination = out / name
    if valid_parquet(destination):
        return name, True, "cached"
    partial = destination.with_suffix(destination.suffix + ".part")
    url = BASE.format(repo=repo, path=remote)
    command = [
        "curl", "-fL", "--retry", "5", "--retry-all-errors", "-C", "-",
        "-o", str(partial), url,
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not valid_parquet(partial):
        if partial.exists():
            partial.unlink()
        command = [
            "curl", "-fL", "--retry", "5", "--retry-all-errors",
            "-o", str(partial), url,
        ]
        result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not valid_parquet(partial):
        detail = result.stderr[-300:] or "invalid parquet footer; pyarrow is required"
        return name, False, detail
    partial.replace(destination)
    return name, True, f"{destination.stat().st_size / 2**20:.0f} MiB"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out",
        nargs="?",
        type=Path,
        default=Path(
            os.environ.get(
                "V8_RAW",
                str(Path.home() / "yauntyours/MetaModel/v8data/raw"),
            )
        ),
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, item, out) for item in FILES]
        for future in concurrent.futures.as_completed(futures):
            name, ok, detail = future.result()
            completed += int(ok)
            print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    print(f"downloaded {completed}/{len(FILES)} V9 expansion shards")
    return 0 if completed == len(FILES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
