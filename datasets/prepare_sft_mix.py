#!/usr/bin/env python3
"""Build a mixed SFT JSONL from identity, Alpaca, Dolly, and Chinese Alpaca."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

GENERAL_SYSTEMS = {
    "alpaca": "You are a helpful assistant.",
    "dolly": "You are a helpful assistant.",
    "alpaca_zh": "你是一个乐于助人的助手。",
}
INPUT_LABELS = {"alpaca": "Input:", "alpaca_zh": "输入：", "dolly": "Context:"}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: {exc}") from exc
    return rows


def read_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(user: str, assistant: str) -> str:
    payload = user.strip() + "\x00" + assistant.strip()
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def make_record(system: str, user: str, assistant: str, source: str, rid: int) -> dict:
    return {
        "id": rid,
        "source": source,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": assistant.strip()},
        ],
    }


def general_examples(
    rows: list[dict], source: str, val_count: int, max_chars: int, seed: int
) -> tuple[list[dict], list[dict]]:
    cleaned = []
    input_label = INPUT_LABELS[source]
    for row in rows:
        user = str(row.get("instruction", "")).strip()
        extra = str(row.get("input" if source != "dolly" else "context", "")).strip()
        assistant = str(row.get("output" if source != "dolly" else "response", "")).strip()
        if extra:
            user = f"{user}\n\n{input_label}\n{extra}"
        if not user or not assistant:
            continue
        if len(user) + len(assistant) > max_chars:
            continue
        cleaned.append({"user": user, "assistant": assistant})
    rng = random.Random(seed)
    rng.shuffle(cleaned)
    return cleaned[val_count:], cleaned[:val_count]


def identity_pool(rows: list[dict]) -> list[dict]:
    unique = []
    seen = set()
    for row in rows:
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            continue
        key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        unique.append({"source": "identity", "messages": messages})
    return unique


def sample_identity(rows: list[dict], limit: int, seed: int) -> list[dict]:
    pool = identity_pool(rows)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in pool:
        first_user = next(
            (m["content"] for m in row["messages"] if m.get("role") == "user"), ""
        )
        groups[first_user].append(row)
    rng = random.Random(seed)
    users = list(groups)
    rng.shuffle(users)
    for user in users:
        rng.shuffle(groups[user])
    selected = []
    while len(selected) < limit:
        progressed = False
        for user in users:
            if groups[user] and len(selected) < limit:
                selected.append(groups[user].pop())
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    p.add_argument(
        "--identity_train", type=Path, default=root / "datasets/sft/identity_train.jsonl"
    )
    p.add_argument(
        "--identity_val", type=Path, default=root / "datasets/sft/identity_val.jsonl"
    )
    p.add_argument(
        "--alpaca", type=Path, default=root / "datasets/sft_public/alpaca_data.json"
    )
    p.add_argument(
        "--dolly",
        type=Path,
        default=root / "datasets/sft_public/databricks-dolly-15k.jsonl",
    )
    p.add_argument(
        "--alpaca_zh",
        type=Path,
        default=root / "datasets/sft_public/alpaca_gpt4_data_zh.json",
    )
    p.add_argument(
        "--out_train", type=Path, default=root / "datasets/sft_mix_v2_train.jsonl"
    )
    p.add_argument(
        "--out_val", type=Path, default=root / "datasets/sft_mix_v2_val.jsonl"
    )
    p.add_argument("--identity_limit", type=int, default=2000)
    p.add_argument("--val_identity", type=int, default=200)
    p.add_argument("--val_alpaca", type=int, default=500)
    p.add_argument("--val_dolly", type=int, default=500)
    p.add_argument("--val_alpaca_zh", type=int, default=500)
    p.add_argument("--max_chars", type=int, default=20000)
    p.add_argument("--seed", type=int, default=2028)
    args = p.parse_args()

    identity = sample_identity(read_jsonl(args.identity_train), args.identity_limit, args.seed)
    identity_val = identity_pool(read_jsonl(args.identity_val))
    random.Random(args.seed + 1).shuffle(identity_val)
    identity_val = identity_val[: args.val_identity]

    sources = {
        "alpaca": general_examples(
            read_json(args.alpaca), "alpaca", args.val_alpaca, args.max_chars, args.seed + 10
        ),
        "dolly": general_examples(
            read_jsonl(args.dolly), "dolly", args.val_dolly, args.max_chars, args.seed + 11
        ),
        "alpaca_zh": general_examples(
            read_json(args.alpaca_zh),
            "alpaca_zh",
            args.val_alpaca_zh,
            args.max_chars,
            args.seed + 12,
        ),
    }

    val_fingerprints = {
        fingerprint(row["user"], row["assistant"])
        for train_rows, val_rows in sources.values()
        for row in val_rows
    }

    train = []
    for row in identity:
        train.append({"id": len(train), "source": "identity", "messages": row["messages"]})
    seen_public = set()
    for source, (train_rows, _) in sources.items():
        system = GENERAL_SYSTEMS[source]
        for i, row in enumerate(train_rows):
            fp = fingerprint(row["user"], row["assistant"])
            if fp in val_fingerprints or fp in seen_public:
                continue
            seen_public.add(fp)
            train.append(make_record(system, row["user"], row["assistant"], source, len(train)))

    random.Random(args.seed + 2).shuffle(train)
    for i, row in enumerate(train):
        row["id"] = i

    val = []
    for row in identity_val:
        val.append({"id": len(val), "source": "identity", "messages": row["messages"]})
    for source, (_, val_rows) in sources.items():
        system = GENERAL_SYSTEMS[source]
        for row in val_rows:
            val.append(make_record(system, row["user"], row["assistant"], source, len(val)))

    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    with args.out_train.open("w", encoding="utf-8") as fh:
        for row in train:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with args.out_val.open("w", encoding="utf-8") as fh:
        for row in val:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    train_counts: dict[str, int] = defaultdict(int)
    for row in train:
        train_counts[row["source"]] += 1
    val_counts: dict[str, int] = defaultdict(int)
    for row in val:
        val_counts[row["source"]] += 1
    print(f"train {len(train):,} {dict(train_counts)}")
    print(f"val   {len(val):,} {dict(val_counts)}")
    print(f"wrote {args.out_train} and {args.out_val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
