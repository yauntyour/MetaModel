#!/usr/bin/env python3
"""Evaluate a V9 checkpoint on mixed and per-source validation splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import torch

from model import MetaModel, ModelConfig
from train import (
    TokenStream,
    accumulate_route_metrics,
    autocast,
    compute_model_loss,
    finalize_route_metrics,
    route_metrics_to_dict,
    validation_offsets,
)


def evaluate_split(
    model,
    path: Path,
    seq_len: int,
    batch_size: int,
    windows: int,
    device: torch.device,
    use_bf16: bool,
) -> dict:
    available = path.stat().st_size // 4
    split_seq_len = min(seq_len, available - 2)
    if split_seq_len < 2:
        raise RuntimeError(f"{path}: too few tokens for validation")
    stream = TokenStream(path, split_seq_len)
    offsets = validation_offsets(stream, windows)
    loss_sum = ce_sum = aux_sum = 0.0
    route_sums: dict = {}
    tokens = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(offsets) - batch_size + 1, batch_size):
            ids, targets = stream.batch(offsets[start : start + batch_size])
            ids = ids.to(device)
            targets = targets.to(device)
            with autocast(device, use_bf16):
                loss, ce, aux, metrics = compute_model_loss(model, ids, targets)
            n = ids.numel()
            loss_sum += float(loss) * n
            ce_sum += float(ce) * n
            aux_sum += float(aux) * n
            accumulate_route_metrics(route_sums, metrics, n)
            tokens += n
    if tokens == 0:
        raise RuntimeError(f"no validation windows for {path}")
    return {
        "tokens": tokens,
        "seq_len": split_seq_len,
        "loss": loss_sum / tokens,
        "ce": ce_sum / tokens,
        "aux": aux_sum / tokens,
        "route": route_metrics_to_dict(finalize_route_metrics(route_sums, tokens)),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="bf16")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(checkpoint["config"])
    model = MetaModel(cfg)
    state = {
        key.removeprefix("_orig_mod.").removeprefix("module."): value
        for key, value in checkpoint["model"].items()
    }
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    use_bf16 = args.dtype == "bf16" and device.type == "cuda"
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    result = {
        "checkpoint": str(args.ckpt),
        "preset": meta["preset"],
        "variant": meta.get("variant"),
        "mixed": evaluate_split(
            model,
            args.data_root / meta["bins"]["val"],
            cfg.max_seq_len,
            args.batch,
            args.windows,
            device,
            use_bf16,
        ),
        "sources": {},
    }
    source_root = args.data_root / f"{meta['preset']}_val_sources"
    for name in meta["val_source_bins"]:
        result["sources"][name] = evaluate_split(
            model,
            source_root / f"{name}.bin",
            cfg.max_seq_len,
            args.batch,
            args.windows,
            device,
            use_bf16,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
