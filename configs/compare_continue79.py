"""Compare the continue79 best and final checkpoints."""

from __future__ import annotations

import sys

import torch

best_path, final_path = sys.argv[1], sys.argv[2]


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return ckpt


a = load(best_path)
b = load(final_path)

for tag, ckpt in (("best", a), ("final", b)):
    print(
        tag,
        "step", ckpt.get("step"),
        "best_val", ckpt.get("best_val"),
        "keys", sorted(k for k in ckpt if k not in ("model",)),
        "tensors", len(ckpt["model"]),
    )

ka, kb = set(a["model"]), set(b["model"])
print("only_best", sorted(ka - kb)[:5], "only_final", sorted(kb - ka)[:5])

rows = []
for key in sorted(ka & kb):
    ta, tb = a["model"][key], b["model"][key]
    if ta.shape != tb.shape:
        print("shape mismatch", key, ta.shape, tb.shape)
        continue
    ta = ta.float()
    tb = tb.float()
    diff = (ta - tb).abs()
    na = ta.norm().item()
    rows.append(
        (
            diff.max().item(),
            (diff.norm().item() / max(na, 1e-12)),
            key,
            na,
        )
    )

rows.sort(reverse=True)
tot_a = sum(r[3] ** 2 for r in rows) ** 0.5
print(f"tensors compared: {len(rows)}, total L2 of best: {tot_a:.3f}")
print("worst 10 by relative diff:")
for mx, rel, key, na in rows[:10]:
    print(f"  {rel:8.4f} rel | {mx:9.5f} maxabs | {key}")

rel_all = [r[1] for r in rows]
print(
    "median rel diff %.4f, mean %.4f, max %.4f"
    % (sorted(rel_all)[len(rel_all) // 2], sum(rel_all) / len(rel_all), max(rel_all))
)
