"""Dump raw greedy tokens for one chat prompt (diagnostics)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import MetaModel, ModelConfig

IM_START, IM_END, EOS = 6, 7, 2
ckpt_path, tok_path, prompt = sys.argv[1], sys.argv[2], sys.argv[3]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 40

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
cfg = ModelConfig.from_dict(ckpt["config"])
model = MetaModel(cfg)
model.load_state_dict(ckpt["model"], strict=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device).eval()

tok = Tokenizer.from_file(tok_path)
seg = lambda role, text: [IM_START] + tok.encode(f"{role}\n{text}", add_special_tokens=False).ids + [IM_END]
ids = seg("system", "你是一个乐于助人的助手。") + seg("user", prompt) + [IM_START]

print("prompt tokens:", len(ids))
out: list[int] = []
with torch.inference_mode():
    for step in range(steps):
        logits = model(torch.tensor([ids + out], device=device)).logits[0, -1].float()
        probs = torch.softmax(logits, dim=-1)
        top = torch.topk(probs, 3)
        nxt = int(top.indices[0])
        top3 = ", ".join(
            f"{tok.id_to_token(int(i))!r}:{p:.3f}"
            for i, p in zip(top.indices, top.values)
        )
        print(f"{step:3d} id={nxt:5d} {tok.id_to_token(nxt)!r} p={top.values[0]:.3f} | {top3}")
        if nxt in (IM_END, EOS):
            print("stop token")
            break
        out.append(nxt)

print("decoded:", repr(tok.decode(out, skip_special_tokens=False)))
