"""Plain text completion for a MetaModel checkpoint (no chat template)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import MetaModel, ModelConfig  # noqa: E402

IM_START, IM_END, EOS = 6, 7, 2


def load(path: Path, device: torch.device) -> MetaModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = MetaModel(cfg)
    state = {
        k.removeprefix("_orig_mod.").removeprefix("module."): v
        for k, v in ckpt["model"].items()
    }
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer/yi64k")
    p.add_argument("--prompt", required=True)
    p.add_argument("--max_new_tokens", type=int, default=48)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    model = load(args.ckpt, device)
    tok = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))

    ids = [IM_START] + tok.encode(args.prompt, add_special_tokens=False).ids
    out: list[int] = []
    with torch.inference_mode():
        for _ in range(args.max_new_tokens):
            logits = model(torch.tensor([ids + out], device=device)).logits[0, -1].float()
            if args.temperature <= 0:
                nxt = int(logits.argmax())
            else:
                probs = torch.softmax(logits / args.temperature, dim=-1)
                if args.top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    keep = torch.cumsum(sp, -1) - sp <= args.top_p
                    keep[0] = True
                    probs = torch.zeros_like(probs).scatter(0, si[keep], sp[keep])
                    probs = probs / probs.sum()
                nxt = int(torch.multinomial(probs, 1))
            if nxt in (IM_END, EOS):
                break
            out.append(nxt)

    print(tok.decode(ids[1:] + out, skip_special_tokens=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
