#!/usr/bin/env python3
"""Download new v8 corpus shards on the cloud host (hf-mirror, resumable)."""
from __future__ import annotations

import concurrent.futures
import subprocess
import sys
import time
from pathlib import Path

BASE = "https://hf-mirror.com/datasets/{repo}/resolve/main/{path}"

FILES = [
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/003_00000.parquet", "en_003.parquet", 2152437524),
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/004_00000.parquet", "en_004.parquet", 2152338550),
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/005_00000.parquet", "en_005.parquet", 2152189947),
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/006_00000.parquet", "en_006.parquet", 2152689867),
    ("opencsg/chinese-fineweb-edu-v2", "data/00000.parquet", "zh_00000.parquet", 973012217),
    ("opencsg/chinese-fineweb-edu-v2", "data/00001.parquet", "zh_00001.parquet", 972126163),
    ("opencsg/chinese-fineweb-edu-v2", "data/00002.parquet", "zh_00002.parquet", 968039747),
    ("opencsg/chinese-fineweb-edu-v2", "data/00003.parquet", "zh_00003.parquet", 970983037),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00000-of-00064.parquet", "math_00000.parquet", 286267316),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00001-of-00064.parquet", "math_00001.parquet", 288474354),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00002-of-00064.parquet", "math_00002.parquet", 287634720),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00003-of-00064.parquet", "math_00003.parquet", 284689405),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00004-of-00064.parquet", "math_00004.parquet", 284684820),
    ("HuggingFaceTB/finemath", "finemath-4plus/train-00005-of-00064.parquet", "math_00005.parquet", 284773965),
    ("HuggingFaceTB/smollm-corpus", "python-edu/train-00000-of-00002.parquet", "code_00000.parquet", 321933475),
    ("HuggingFaceTB/smollm-corpus", "python-edu/train-00001-of-00002.parquet", "code_00001.parquet", 321969574),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00000-of-00104.parquet", "cosmo_00000.parquet", 1174424341),
    ("codeparrot/github-code", "data/train-00000-of-01126.parquet", "gh_00000.parquet", 285840384),
    ("codeparrot/github-code", "data/train-00001-of-01126.parquet", "gh_00001.parquet", 288848766),
    ("codeparrot/github-code", "data/train-00002-of-01126.parquet", "gh_00002.parquet", 290762148),
    ("codeparrot/github-code", "data/train-00003-of-01126.parquet", "gh_00003.parquet", 286618668),
    ("codeparrot/codeparrot-clean", "file-000000000001.json.gz", "py_clean_001.json.gz", 246127841),
    ("codeparrot/codeparrot-clean", "file-000000000002.json.gz", "py_clean_002.json.gz", 247721570),
    ("codeparrot/codeparrot-clean", "file-000000000003.json.gz", "py_clean_003.json.gz", 246893081),
    ("codeparrot/codeparrot-clean", "file-000000000004.json.gz", "py_clean_004.json.gz", 247262322),
    ("bigcode/the-stack-smol", "data/python/data.json", "stk_python.json", 86969704),
    ("bigcode/the-stack-smol", "data/javascript/data.json", "stk_javascript.json", 135882643),
    ("bigcode/the-stack-smol", "data/java/data.json", "stk_java.json", 69753605),
    ("bigcode/the-stack-smol", "data/c++/data.json", "stk_cpp.json", 154186128),
    ("bigcode/the-stack-smol", "data/go/data.json", "stk_go.json", 112206624),
    ("bigcode/the-stack-smol", "data/rust/data.json", "stk_rust.json", 138631878),
    ("bigcode/the-stack-smol", "data/typescript/data.json", "stk_typescript.json", 72250939),
    ("bigcode/the-stack-smol", "data/php/data.json", "stk_php.json", 57809539),
    ("bigcode/the-stack-smol", "data/ruby/data.json", "stk_ruby.json", 43518722),
    ("bigcode/the-stack-smol", "data/c-sharp/data.json", "stk_csharp.json", 69156725),
    ("bigcode/the-stack-smol", "data/sql/data.json", "stk_sql.json", 158040830),
]


def fetch(item: tuple[str, str, str, int], out: Path) -> tuple[str, bool, str]:
    repo, path, name, size = item
    dest = out / name
    if dest.exists() and dest.stat().st_size == size:
        return name, True, "cached"
    url = BASE.format(repo=repo, path=path)
    t0 = time.time()
    for attempt in range(1, 7):
        proc = subprocess.run(
            ["curl", "-sL", "--retry", "3", "-C", "-", "-o", str(dest), url],
            capture_output=True,
            text=True,
        )
        have = dest.stat().st_size if dest.exists() else 0
        if have == size:
            mb = size / 1e6
            return name, True, f"{mb:.0f}MB {time.time()-t0:.0f}s"
        print(f"  {name}: attempt {attempt} have {have}/{size} rc={proc.returncode} {proc.stderr[:120]}", flush=True)
        time.sleep(3)
    return name, False, f"incomplete {dest.stat().st_size if dest.exists() else 0}/{size}"


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, item, out) for item in FILES]
        for fut in concurrent.futures.as_completed(futures):
            name, good, info = fut.result()
            ok += int(good)
            print(f"[{'OK' if good else 'FAIL'}] {name}: {info}", flush=True)
    print(f"done {ok}/{len(FILES)}")
    raise SystemExit(0 if ok == len(FILES) else 1)


if __name__ == "__main__":
    main()