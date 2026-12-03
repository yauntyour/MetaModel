#!/usr/bin/env python3
"""Profile one complete MetaModel optimizer step on a single GPU."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from model import MetaModel, ModelConfig
from train import TokenStream, WindowSampler, autocast, build_optimizer, load_manifest


def make_args(lr: float = 1e-4) -> SimpleNamespace:
    return SimpleNamespace(
        lr=lr,
        wd=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        ademamix_lr_scale=1.0,
        ademamix_alpha=4.0,
        ademamix_beta2=0.999,
        ademamix_beta3=0.999,
        ademamix_beta3_warmup=2000,
        ademamix_alpha_warmup=2000,
        router_lr_scale=0.01,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--no-grad-checkpoint", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    vocab, bins, _ = load_manifest(args.meta)
    stream = TokenStream(bins["train"], args.seq_len)
    sampler = WindowSampler(stream, 2029)
    cfg = ModelConfig(
        vocab_size=vocab,
        d_model=1024,
        n_heads=8,
        n_layers=7,
        n_experts=8,
        top_k=2,
        max_seq_len=args.seq_len,
        moe_ratio=4,
        layer_hops=6,
        anchor_layers=(0, 3, 6),
        anchor_after_hops=(0, 3, 6),
        layer_aux_coef=0.05,
        layer_self_coef=0.05,
        layer_reuse_coef=0.05,
        layer_reuse_alpha=1.0,
    )
    model = MetaModel(cfg).to(device)
    model.grad_checkpointing = not args.no_grad_checkpoint
    model.train()
    optimizer = build_optimizer(model, make_args())

    def run_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            offsets = sampler.batch(args.batch)
            ids, targets = stream.batch(offsets)
            ids = ids.to(device)
            targets = targets.to(device)
            with autocast(device, True):
                loss, _, _, _ = model.compute_loss_with_metrics(ids, targets)
            (loss / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

    for _ in range(2):
        run_step()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(args.steps):
        run_step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    tokens = args.steps * args.grad_accum * args.batch * args.seq_len
    print(f"benchmark batch={args.batch} ga={args.grad_accum} "
          f"step_s={elapsed / args.steps:.3f} tok_s={tokens / elapsed:.1f} "
          f"peak_mib={torch.cuda.max_memory_allocated() / 2**20:.1f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        run_step()
    prof.export_chrome_trace(str(args.out.with_suffix(".trace.json")))
    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=50)
    args.out.write_text(table, encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
