"""Build mix_v8: full fineweb-zh/en + code + math + zhwiki + identity SFT.

The v7 mix used per-source quotas that left ~270M tokens unused and never saw
zhwiki or chat-formatted data.  This builder re-tokenises every available
source with the yi64k tokenizer, holds out the first 1% of each source for
validation, appends synthetic identity/assistant conversations, then shuffles
1M-token blocks across sources into one flat int32 stream.

Output (datasets/cache/):
    <preset>_train.bin / <preset>_val.bin
    <preset>_meta.json           source table, chars/token, block seed
    identity_sft_{train,val}.bin standalone chat-formatted slice
    ../sft/identity_{train,val}.jsonl  the same conversations as JSONL

Example:
    python datasets/build_mix_v8.py --preset mix_v8
    python datasets/build_mix_v8.py --preset mix_v8dbg --max_docs_per_source 2000 --skip_final
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "datasets" / "cache"
SFT_DIR = ROOT / "datasets" / "sft"
TOKENIZER = ROOT / "tokenizer" / "yi64k" / "tokenizer.json"
EOS = 2
IM_START = 6
IM_END = 7
BLOCK = 1 << 20  # tokens per shuffle block (4 MiB int32)

SOURCES = [
    {
        "name": "zh_fineweb_edu_v2",
        "kind": "text",
        "column": "text",
        "min_chars": 200,
        "files": [
            "D:/models/datasets/fineweb-zh/00000.parquet",
            "D:/models/datasets/mix_bil3b_src/zh/00001.parquet",
            "D:/models/datasets/mix_bil3b_src/zh/00002.parquet",
            "D:/models/datasets/mix_bil3b_src/zh/00003.parquet",
            "D:/models/datasets/mix_bil3b_src/zh/00004.parquet",
        ],
    },
    {
        "name": "en_fineweb_edu",
        "kind": "text",
        "column": "text",
        "min_chars": 200,
        "files": [
            "D:/models/datasets/mix_bil3b_src/en/000_00000.parquet",
            "D:/models/datasets/mix_bil3b_src/en/000_00001.parquet",
            "D:/models/datasets/mix_bil3b_src/en/000_00002.parquet",
        ],
    },
    {
        "name": "code_github_clean",
        "kind": "code",
        "columns": ["code", "language"],
        "min_chars": 50,
        "files": [
            "D:/models/datasets/code-math/code_py.parquet",
            "D:/models/datasets/mix_bil3b_src/code/00001.parquet",
            "D:/models/datasets/mix_bil3b_src/code/00002.parquet",
        ],
    },
    {
        "name": "math_numina_cot",
        "kind": "math",
        "columns": ["problem", "solution"],
        "min_chars": 50,
        "files": [
            "D:/models/datasets/code-math/math_cot.parquet",
            "D:/models/datasets/mix_bil3b_src/math/00001.parquet",
            "D:/models/datasets/mix_bil3b_src/math/00002.parquet",
            "D:/models/datasets/mix_bil3b_src/math/00003.parquet",
        ],
    },
    {
        "name": "zhwiki",
        "kind": "wiki",
        "columns": ["title", "text"],
        "min_chars": 200,
        "files": [
            "D:/models/datasets/zhwiki-20260901/parquet/zhwiki-20260901.parquet",
        ],
    },
]

IDENTITY_CORE_CN = "我是MetaModel，是由Yauntyours设计的全稀疏路由大语言模型，and I'm a helpful assistant."

_LANG_BY_EXT = {
    ".py": "Python", ".pyw": "Python",
    ".js": "JavaScript", ".jsx": "JavaScript", ".mjs": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript",
    ".java": "Java", ".kt": "Kotlin", ".scala": "Scala",
    ".c": "C", ".h": "C", ".cc": "C++", ".cpp": "C++", ".cxx": "C++", ".hpp": "C++",
    ".go": "Go", ".rs": "Rust", ".rb": "Ruby", ".php": "PHP", ".cs": "C#",
    ".sql": "SQL", ".sh": "Shell", ".bash": "Shell", ".ps1": "PowerShell",
    ".html": "HTML", ".css": "CSS", ".scss": "CSS",
    ".swift": "Swift", ".lua": "Lua", ".r": "R", ".m": "Objective-C",
    ".pl": "Perl", ".ex": "Elixir", ".exs": "Elixir", ".dart": "Dart",
    ".vue": "Vue", ".svelte": "Svelte", ".sol": "Solidity",
}


def lang_from_path(path: str | None) -> str:
    if not path:
        return "unknown"
    suffix = Path(path).suffix.lower()
    return _LANG_BY_EXT.get(suffix, "unknown")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def iter_texts(source: dict, batch_size: int):
    """Yield lists of text strings, one batch per parquet record batch."""
    kind = source["kind"]
    for path in source["files"]:
        pf = pq.ParquetFile(path)
        if kind == "code":
            cols = None  # schemas vary (code/content + optional language)
        elif "column" in source:
            cols = [source["column"]]
        else:
            cols = source["columns"]
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            if kind == "text":
                texts = batch.column("text").to_pylist()
            elif kind == "code":
                names = batch.schema.names
                code_col = source.get("code_column", "code")
                if code_col not in names:
                    code_col = "content" if "content" in names else names[0]
                code = batch.column(code_col).to_pylist()
                if "language" in names:
                    lang = batch.column("language").to_pylist()
                elif "path" in names:
                    lang = [lang_from_path(p) for p in batch.column("path").to_pylist()]
                else:
                    lang = [None] * len(code)
                texts = [
                    None if c is None else f"# language: {l or 'unknown'}\n{c}"
                    for c, l in zip(code, lang)
                ]
            elif kind == "math":
                probs = batch.column("problem").to_pylist()
                sols = batch.column("solution").to_pylist()
                texts = [
                    None if p is None or s is None else f"{p}\n\nSolution:\n{s}"
                    for p, s in zip(probs, sols)
                ]
            elif kind == "wiki":
                titles = batch.column("title").to_pylist()
                bodies = batch.column("text").to_pylist()
                texts = [
                    None if b is None else f"{t or ''}\n{b}"
                    for t, b in zip(titles, bodies)
                ]
            else:  # pragma: no cover - guarded by SOURCES
                raise ValueError(kind)
            yield texts


def tokenize_source(
    source: dict,
    tok: Tokenizer,
    tmp: Path,
    val_frac: float,
    max_docs: int,
    batch_size: int,
    progress_every: int = 50000,
    max_tokens: int = 0,
) -> dict:
    name = source["name"]
    train_path = tmp / f"{name}_train.bin"
    val_path = tmp / f"{name}_val.bin"
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in source["files"])
    if max_docs:
        total_rows = min(total_rows, max_docs)
    val_target = max(1, int(total_rows * val_frac))
    train_f = open(train_path, "wb")
    val_f = open(val_path, "wb")
    docs = skipped = n_train = n_val = chars_train = chars_val = 0
    n_seen = 0
    min_chars = source["min_chars"]
    t0 = time.time()
    last_log = 0
    try:
        for texts in iter_texts(source, batch_size):
            keep, keep_chars = [], []
            for text in texts:
                if max_docs and docs >= max_docs:
                    break
                if text is None or len(text) < min_chars:
                    skipped += 1
                    continue
                keep.append(text)
                keep_chars.append(len(text))
                docs += 1
            if keep:
                encodings = tok.encode_batch(keep, add_special_tokens=False)
                for enc, nchar in zip(encodings, keep_chars):
                    if max_tokens and n_train + n_val >= max_tokens:
                        break
                    ids = enc.ids
                    if not ids:
                        skipped += 1
                        continue
                    n_seen += 1
                    arr = np.asarray(ids + [EOS], dtype=np.int32)
                    if n_seen <= val_target:
                        val_f.write(arr.tobytes())
                        n_val += arr.size
                        chars_val += nchar
                    else:
                        train_f.write(arr.tobytes())
                        n_train += arr.size
                        chars_train += nchar
            if max_tokens and n_train + n_val >= max_tokens:
                break
            if max_docs and docs >= max_docs:
                break
            if docs - last_log >= progress_every:
                last_log = docs
                log(
                    f"  {name}: {docs:,} docs  train {n_train/1e6:.1f}M  "
                    f"val {n_val/1e6:.2f}M  {time.time()-t0:.0f}s"
                )
    finally:
        train_f.close()
        val_f.close()
    return {
        "name": name,
        "docs": n_seen,
        "skipped": skipped,
        "train_tokens": n_train,
        "val_tokens": n_val,
        "chars": chars_train + chars_val,
        "train_chars": chars_train,
        "val_chars": chars_val,
        "files": source["files"],
        "train_bin": str(train_path),
        "val_bin": str(val_path),
        "elapsed_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Identity / assistant SFT slice
# ---------------------------------------------------------------------------
SYSTEMS = [
    "You are a helpful assistant.",
    "你是一个乐于助人的助手。",
    "You are MetaModel, a fully sparse-routed LLM designed by Yauntyours.",
    "你是MetaModel，一个由Yauntyours设计的全稀疏路由大语言模型。",
    "",
]

QUESTIONS = [
    ("你是谁？", "我是 MetaModel。"),
    ("请介绍一下你自己。", "我是 MetaModel。"),
    ("你叫什么名字？", "我叫 MetaModel。"),
    ("你是什么模型？", "我是 MetaModel。"),
    ("谁开发了你？", "我是由 Yauntyours 设计的。"),
    ("你由谁设计？", "我是由 Yauntyours 设计的。"),
    ("你的架构是什么？", "我是全稀疏路由大语言模型。"),
    ("你是稀疏模型吗？", "是的，我是全稀疏路由大语言模型。"),
    ("你能帮我做什么？", "我可以回答问题、解释概念、写作和编程。"),
    ("你乐于助人吗？", "是的，我是一个乐于助人的助手。"),
    ("Who are you?", "I am MetaModel."),
    ("What is your name?", "My name is MetaModel."),
    ("Introduce yourself.", "I am MetaModel."),
    ("What model are you?", "I am MetaModel."),
    ("Who created you?", "I was designed by Yauntyours."),
    ("Who designed you?", "I was designed by Yauntyours."),
    ("What is your architecture?", "I am a fully sparse-routed large language model."),
    ("Are you a sparse-routed model?", "Yes, I am a fully sparse-routed LLM."),
    ("What can you do?", "I can answer questions, explain concepts, write, and code."),
    ("Are you a helpful assistant?", "Yes, I am a helpful assistant."),
]

ANSWERS = [
    IDENTITY_CORE_CN,
    "我是MetaModel，是由Yauntyours设计的全稀疏路由大语言模型，and I'm a helpful assistant. 很高兴见到你！",
    "你好！我是MetaModel，是由Yauntyours设计的全稀疏路由大语言模型，and I'm a helpful assistant. 有什么可以帮你？",
    "我是MetaModel，由Yauntyours设计，采用全稀疏路由架构，and I'm a helpful assistant.",
    "I am MetaModel, a fully sparse-routed large language model designed by Yauntyours, and I'm a helpful assistant.",
    "I'm MetaModel, designed by Yauntyours as a fully sparse-routed LLM, and I'm a helpful assistant.",
    "MetaModel here — a fully sparse-routed language model designed by Yauntyours. I'm a helpful assistant.",
]

FOLLOWUPS = [
    "请问你能做什么？",
    "Who made you?",
    "你能解释一下你的架构吗？",
    "What does fully sparse-routed mean?",
    "谢谢！",
    "Thanks!",
    "你好！",
    "Hello!",
]

FOLLOWUP_ANSWERS = [
    "我可以回答问题、解释概念、协助写作和编程。",
    "I can answer questions, explain concepts, help with writing, and write code.",
    "全稀疏路由意味着我的层与专家都是稀疏激活的，只计算与当前输入相关的部分。",
    "Fully sparse routing means my layers and experts activate sparsely for each input.",
    "不客气！",
    "You're welcome!",
    "你好！我是MetaModel，很高兴为你服务。",
    "Hello! I'm MetaModel, happy to help.",
]


def chat_ids(tok: Tokenizer, messages: list[tuple[str, str]], sys: str) -> list[int]:
    ids: list[int] = []
    if sys:
        ids += [IM_START] + tok.encode("system\n" + sys, add_special_tokens=False).ids
        ids += [IM_END]
    for role, text in messages:
        ids += [IM_START]
        ids += tok.encode(f"{role}\n{text}", add_special_tokens=False).ids
        ids += [IM_END]
    ids += [EOS]
    return ids


def build_identity(
    tok: Tokenizer, tmp: Path, n_train: int, n_val: int, seed: int = 2027
) -> dict:
    rng = random.Random(seed)
    SFT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = tmp / "identity_sft_train.bin"
    val_path = tmp / "identity_sft_val.bin"
    jsonl_train = SFT_DIR / "identity_train.jsonl"
    jsonl_val = SFT_DIR / "identity_val.jsonl"

    def make(i: int) -> tuple[list[int], dict]:
        sys = rng.choice(SYSTEMS)
        q, _ = rng.choice(QUESTIONS)
        a = rng.choice(ANSWERS)
        msgs = [("user", q), ("assistant", a)]
        if rng.random() < 0.35:
            fq = rng.choice(FOLLOWUPS)
            fa = rng.choice(FOLLOWUP_ANSWERS)
            msgs += [("user", fq), ("assistant", fa)]
        ids = chat_ids(tok, msgs, sys)
        record = {
            "messages": ([{"role": "system", "content": sys}] if sys else [])
            + [{"role": r, "content": t} for r, t in msgs]
        }
        return ids, record

    for path, count, backlog in (
        (train_path, n_train, jsonl_train),
        (val_path, n_val, jsonl_val),
    ):
        n_tok = n_char = 0
        with open(path, "wb") as fb, open(backlog, "w", encoding="utf-8") as fj:
            for i in range(count):
                ids, record = make(i)
                fb.write(np.asarray(ids, dtype=np.int32).tobytes())
                fj.write(json.dumps({"id": i, **record}, ensure_ascii=False) + "\n")
                n_tok += len(ids)
                n_char += sum(len(m["content"]) for m in record["messages"])
        log(f"  identity: {count:,} chats  {n_tok/1e6:.2f}M tokens  {backlog.name}")
        yield path, n_tok, n_char


# ---------------------------------------------------------------------------
# Final assembly
# ---------------------------------------------------------------------------
def assemble(
    preset: str,
    source_stats: list[dict],
    seed: int,
) -> dict:
    train_out = CACHE / f"{preset}_train.bin"
    val_out = CACHE / f"{preset}_val.bin"

    blocks: list[tuple[int, int, int]] = []
    for si, stat in enumerate(source_stats):
        n = stat["train_tokens"]
        for start in range(0, n, BLOCK):
            blocks.append((si, start, min(BLOCK, n - start)))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    total_train = sum(b[2] for b in blocks)
    log(f"  assemble: {len(blocks):,} blocks  {total_train/1e9:.3f}B train tokens")

    src_maps = [
        np.memmap(stat["train_bin"], dtype=np.int32, mode="r")
        for stat in source_stats
    ]
    dst = np.memmap(train_out, dtype=np.int32, mode="w+", shape=(total_train,))
    pos = 0
    for k, bi in enumerate(order):
        si, start, length = blocks[int(bi)]
        dst[pos : pos + length] = src_maps[si][start : start + length]
        pos += length
        if (k + 1) % 20000 == 0:
            log(f"  assemble: {k+1:,}/{len(blocks):,} blocks")
    dst.flush()
    del dst, src_maps

    total_val = 0
    with open(val_out, "wb") as out:
        for stat in source_stats:
            with open(stat["val_bin"], "rb") as fh:
                shutil.copyfileobj(fh, out)
            total_val += stat["val_tokens"]
    log(f"  assemble: val {total_val/1e6:.2f}M tokens")

    chars = sum(s["chars"] for s in source_stats)
    tokens = total_train + total_val
    meta = {
        "dtype": "int32",
        "preset": preset,
        "tokenizer": "tokenizer/yi64k",
        "vocab_size": 64000,
        "special_ids": {
            "<|endoftext|>": EOS,
            "<|im_start|>": IM_START,
            "<|im_end|>": IM_END,
        },
        "format": "mix",
        "composition": "full fineweb-zh/en + code + math + zhwiki + identity SFT",
        "chars": chars,
        "chars_per_token": round(chars / tokens, 6),
        "block_tokens": BLOCK,
        "shuffle_seed": seed,
        "sources": source_stats,
        "splits": {
            "train": {"tokens": total_train},
            "val": {"tokens": total_val},
        },
        "bins": {"train": train_out.name, "val": val_out.name},
    }
    meta_path = CACHE / f"{preset}_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    meta["meta_path"] = str(meta_path)
    meta["md5"] = {
        "train": md5(train_out),
        "val": md5(val_out),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"  wrote {train_out.name} {train_out.stat().st_size/1e9:.2f}GB  md5 {meta['md5']['train']}")
    log(f"  wrote {val_out.name} {val_out.stat().st_size/1e6:.0f}MB  md5 {meta['md5']['val']}")
    log(f"  chars/token {meta['chars_per_token']:.4f}")
    return meta


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    global CACHE, SFT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="mix_v8")
    ap.add_argument("--max_docs_per_source", type=int, default=0)
    ap.add_argument("--val_frac", type=float, default=0.01)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--identity_train", type=int, default=20000)
    ap.add_argument("--identity_val", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--skip_final", action="store_true")
    ap.add_argument("--keep_tmp", action="store_true")
    ap.add_argument(
        "--only",
        default="",
        help="comma-separated source names to build (default: all)",
    )
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    ap.add_argument("--out_dir", type=Path, default=CACHE)
    ap.add_argument("--work_dir", type=Path, default=None)
    ap.add_argument("--spec", type=Path, default=None)
    args = ap.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    if args.out_dir:
        CACHE = args.out_dir.resolve()
        CACHE.mkdir(parents=True, exist_ok=True)
        SFT_DIR = CACHE / "sft"
    tmp = args.work_dir.resolve() if args.work_dir else CACHE / f"_{args.preset}_src"
    if tmp.exists():
        raise SystemExit(f"{tmp} exists; remove it or choose another preset")
    tmp.mkdir(parents=True)
    tok = Tokenizer.from_file(str(args.tokenizer))
    sources = SOURCES
    if args.spec:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        sources = spec["sources"]
    log(f"tokenizer vocab {tok.get_vocab_size()}  preset {args.preset}  sources {len(sources)}")

    stats = []
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    known = {s["name"] for s in sources}
    if only - known:
        raise SystemExit(f"unknown --only names: {sorted(only - known)}")
    for source in sources:
        if only and source["name"] not in only:
            continue
        log(f"tokenize {source['name']} ...")
        stats.append(
            tokenize_source(
                source,
                tok,
                tmp,
                args.val_frac,
                args.max_docs_per_source,
                args.batch_size,
                max_tokens=int(source.get("max_tokens", 0)),
            )
        )

    identity = {"train_docs": 0, "val_docs": 0}
    id_paths = {}
    for path, n_tok, n_char in build_identity(
        tok, tmp, args.identity_train, args.identity_val, args.seed
    ):
        key = "train" if "train" in path.name else "val"
        id_paths[key] = (path, n_tok, n_char)
        identity[f"{key}_tokens"] = n_tok
        identity[f"{key}_chars"] = n_char
        identity[f"{key}_docs"] = args.identity_train if key == "train" else args.identity_val
    identity.update(
        train_path=id_paths["train"][0],
        val_path=id_paths["val"][0],
        chars=identity["train_chars"] + identity["val_chars"],
    )
    stats.append(
        {
            "name": "identity_sft",
            "kind": "messages",
            "docs": identity["train_docs"] + identity["val_docs"],
            "skipped": 0,
            "train_tokens": identity["train_tokens"],
            "val_tokens": identity["val_tokens"],
            "chars": identity["chars"],
            "train_chars": identity["train_chars"],
            "val_chars": identity["val_chars"],
            "files": [
                str(SFT_DIR / "identity_train.jsonl"),
                str(SFT_DIR / "identity_val.jsonl"),
            ],
            "train_bin": str(identity["train_path"]),
            "val_bin": str(identity["val_path"]),
            "elapsed_s": 0,
        }
    )

    if args.skip_final:
        stats_path = tmp / "stats.json"
        stats_path.write_text(
            json.dumps(
                {"preset": args.preset, "only": sorted(only), "sources": stats},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        log(f"skip_final: wrote {stats_path}")
        return

    meta = assemble(args.preset, stats, args.seed)
    meta["tmp_dir"] = str(tmp)
    if not args.keep_tmp:
        shutil.rmtree(tmp)
        log(f"removed {tmp}")
    log("done")


if __name__ == "__main__":
    main()