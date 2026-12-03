#!/usr/bin/env python3
"""Assistant-only supervised fine-tuning for MetaModel.

Chats are tokenized with the same template as ``build_mix_v8.py`` and packed
into fixed-length windows.  Loss is computed only on assistant turns; system
and user tokens remain in the context but have ``-100`` labels.  Pretraining
checkpoints initialize model weights only, so SFT always starts with a fresh
optimizer.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from model import MetaModel, ModelConfig
from sft_data import (
    IGNORE_INDEX,
    SFTStats,
    load_cache,
    load_examples,
    load_tokenizer,
    pack_examples,
)
from train import (
    EpochWindowSampler,
    accumulate_route_metrics,
    autocast,
    build_optimizer,
    checkpoint_paths,
    epoch_window_steps,
    finalize_route_metrics,
    format_route_metrics,
    learning_rate,
    load_checkpoint,
    parse_int_tuple,
    pick_device,
    pick_dtype,
    route_metrics_to_dict,
)

ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    data = p.add_argument_group("data")
    data.add_argument(
        "--train_file",
        type=Path,
        default=ROOT / "datasets/sft/identity_train.jsonl",
    )
    data.add_argument(
        "--val_file",
        type=Path,
        default=ROOT / "datasets/sft/identity_val.jsonl",
    )
    data.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "tokenizer/yi64k/tokenizer.json",
    )
    data.add_argument(
        "--train_cache",
        type=Path,
        default=None,
        help="pre-tokenized .npz with ids/labels; skips JSONL tokenization",
    )
    data.add_argument(
        "--val_cache",
        type=Path,
        default=None,
        help="pre-tokenized .npz with ids/labels; skips JSONL tokenization",
    )
    data.add_argument("--seq_len", type=int, default=1024)
    data.add_argument("--batch", type=int, default=2)
    data.add_argument("--grad_accum", type=int, default=4)

    run = p.add_argument_group("run")
    run.add_argument(
        "--init",
        type=str,
        default="none",
        help="weights-only initialization checkpoint; V9 SFT should pass a V9 checkpoint explicitly",
    )
    run.add_argument(
        "--resume",
        default="none",
        help="exact SFT checkpoint path, 'auto', or 'none'",
    )
    run.add_argument(
        "--allow_random_init",
        action="store_true",
        help="allow --init none for smoke tests",
    )
    run.add_argument(
        "--out",
        type=Path,
        default=ROOT / "checkpoints/v9_sft_identity/v9_sft_identity",
    )
    run.add_argument("--epochs", type=int, default=2)
    run.add_argument("--steps", type=int, default=0, help="0 -> epochs * steps/epoch")
    run.add_argument("--stop_at", type=int, default=0)
    run.add_argument("--seed", type=int, default=2027)
    run.add_argument("--device", default="auto")
    run.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto")
    run.add_argument("--grad_checkpoint", action="store_true")
    run.add_argument("--freeze_router", action="store_true")
    run.add_argument("--log_every", type=int, default=10)
    run.add_argument("--eval_every", type=int, default=50)
    run.add_argument("--eval_windows", type=int, default=0, help="0 -> all val windows")

    arch = p.add_argument_group("architecture (random init only)")
    arch.add_argument("--d_model", type=int, default=512)
    arch.add_argument("--n_heads", type=int, default=8)
    arch.add_argument("--n_layers", type=int, default=10)
    arch.add_argument("--n_experts", type=int, default=8)
    arch.add_argument("--top_k", type=int, default=2)
    arch.add_argument("--moe_ratio", type=int, default=2)
    arch.add_argument("--max_seq_len", type=int, default=0)
    arch.add_argument("--layer_hops", type=int, default=0)
    arch.add_argument("--layer_temp", type=float, default=1.0)
    arch.add_argument("--layer_router_input", choices=("mean", "last"), default="mean")
    arch.add_argument("--no_layer_gumbel", action="store_true")
    arch.add_argument("--anchor_layers", type=str, default="")
    arch.add_argument("--anchor_after_hops", type=str, default="")
    arch.add_argument("--moe_aux", type=float, default=1e-2)
    arch.add_argument("--layer_aux", type=float, default=5e-2)
    arch.add_argument("--layer_self", type=float, default=5e-2)
    arch.add_argument("--layer_reuse", type=float, default=5e-2)
    arch.add_argument("--layer_reuse_alpha", type=float, default=1.0)

    opt = p.add_argument_group("optimisation")
    opt.add_argument("--lr", type=float, default=2e-5)
    opt.add_argument("--min_lr", type=float, default=2e-6)
    opt.add_argument("--warmup", type=int, default=20)
    opt.add_argument("--wd", type=float, default=0.01)
    opt.add_argument("--beta1", type=float, default=0.9)
    opt.add_argument("--beta2", type=float, default=0.95)
    opt.add_argument("--eps", type=float, default=1e-8)
    opt.add_argument("--clip", type=float, default=1.0)
    opt.add_argument("--router_lr_scale", type=float, default=0.1)
    opt.add_argument("--aux_scale", type=float, default=1.0)
    opt.add_argument("--ademamix_alpha", type=float, default=2.0)
    opt.add_argument("--ademamix_beta2", type=float, default=0.999)
    opt.add_argument("--ademamix_beta3", type=float, default=0.999)
    opt.add_argument("--ademamix_beta3_warmup", type=int, default=50)
    opt.add_argument("--ademamix_alpha_warmup", type=int, default=50)
    opt.add_argument("--ademamix_lr_scale", type=float, default=1.0)
    return p


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seq_len < 2:
        parser.error("--seq_len must be >= 2")
    if args.batch < 1 or args.grad_accum < 1:
        parser.error("--batch and --grad_accum must be >= 1")
    if args.epochs < 1 or args.steps < 0 or args.stop_at < 0:
        parser.error("--epochs must be >= 1; --steps/--stop_at must be >= 0")
    if args.warmup < 0 or args.log_every < 0 or args.eval_every < 0:
        parser.error("--warmup/--log_every/--eval_every must be >= 0")
    if args.eval_windows < 0:
        parser.error("--eval_windows must be >= 0")
    if args.lr <= 0 or args.min_lr < 0 or args.min_lr > args.lr:
        parser.error("require 0 <= min_lr <= lr and lr > 0")
    if args.max_seq_len and args.max_seq_len < args.seq_len:
        parser.error("--max_seq_len must be >= --seq_len")
    args.device = pick_device(args.device)
    args.use_bf16 = pick_dtype(args.dtype, args.device)
    return args


class PackedSFTStream:
    def __init__(self, examples: list, seq_len: int):
        ids, labels = pack_examples(examples)
        self._set_arrays(ids, labels, seq_len)

    @classmethod
    def from_arrays(
        cls, ids: np.ndarray, labels: np.ndarray, seq_len: int
    ) -> "PackedSFTStream":
        obj = cls.__new__(cls)
        obj._set_arrays(ids, labels, seq_len)
        return obj

    def _set_arrays(self, ids: np.ndarray, labels: np.ndarray, seq_len: int) -> None:
        self.seq_len = seq_len
        self.data = np.asarray(ids, dtype=np.int32)
        self.labels = np.asarray(labels, dtype=np.int32)
        if self.data.ndim != 1 or self.data.shape != self.labels.shape:
            raise ValueError("SFT ids and labels must be flat arrays of equal length")
        self.tokens = int(self.data.size)
        if self.tokens < seq_len + 1:
            raise ValueError(
                f"packed split has {self.tokens} tokens, need at least {seq_len + 1}"
            )
        self.max_offset = self.tokens - seq_len - 1
        self.starts = np.arange(0, self.max_offset + 1, seq_len, dtype=np.int64)

    def batch(self, offsets: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        ids = np.empty((len(offsets), self.seq_len + 1), dtype=np.int64)
        labels = np.empty_like(ids)
        for i, offset in enumerate(offsets):
            start = int(offset)
            ids[i] = self.data[start : start + self.seq_len + 1]
            labels[i] = self.labels[start : start + self.seq_len + 1]
        return (
            torch.from_numpy(ids[:, :-1]).contiguous(),
            torch.from_numpy(labels[:, 1:]).contiguous(),
        )


def sft_forward(
    model: MetaModel,
    ids: torch.Tensor,
    labels: torch.Tensor,
    aux_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, dict]:
    out = model(ids)
    logits = out.logits.reshape(-1, out.logits.size(-1))
    targets = labels.reshape(-1)
    n_valid = int(targets.ne(IGNORE_INDEX).sum().item())
    if n_valid == 0:
        raise RuntimeError("SFT window contains no assistant target tokens")
    ce = F.cross_entropy(
        logits.float(),
        targets,
        ignore_index=IGNORE_INDEX,
    )
    aux = out.aux_loss
    return ce + aux_scale * aux, ce.detach(), aux.detach(), n_valid, out.metrics or {}


@torch.no_grad()
def evaluate(
    model: MetaModel,
    stream: PackedSFTStream,
    offsets: np.ndarray,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    aux_scale: float,
) -> tuple[float, float, float, int, dict]:
    model.eval()
    loss_sum = ce_sum = aux_sum = 0.0
    route_sums: dict = {}
    n_tokens = 0
    for start in range(0, len(offsets), batch_size):
        ids, labels = stream.batch(offsets[start : start + batch_size])
        ids = ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if not labels.ne(IGNORE_INDEX).any():
            continue
        with autocast(device, use_bf16):
            loss, ce, aux, n_valid, metrics = sft_forward(model, ids, labels, aux_scale)
        loss_sum += float(loss) * n_valid
        ce_sum += float(ce) * n_valid
        aux_sum += float(aux) * n_valid
        accumulate_route_metrics(route_sums, metrics, n_valid)
        n_tokens += n_valid
    model.train()
    if n_tokens == 0:
        return float("nan"), float("nan"), float("nan"), 0, {}
    return (
        loss_sum / n_tokens,
        ce_sum / n_tokens,
        aux_sum / n_tokens,
        n_tokens,
        finalize_route_metrics(route_sums, n_tokens),
    )


def append_metrics(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_checkpoint(
    path: Path,
    model: MetaModel,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig,
    args: argparse.Namespace,
    step: int,
    best_ce: float,
    sampler: EpochWindowSampler,
    train_stats: SFTStats,
    val_stats: SFTStats,
) -> None:
    payload = {
        "format": "metamodel-sft-1",
        "config": cfg.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_ce": best_ce,
        "seq_len": args.seq_len,
        "train_tokens": train_stats.tokens,
        "val_tokens": val_stats.tokens,
        "assistant_tokens": train_stats.assistant_tokens,
        "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "numpy_rng": sampler.save_state(),
        "torch_rng": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def pick_resume(args: argparse.Namespace, paths: dict) -> Optional[Path]:
    if args.resume in (None, "", "none"):
        return None
    if args.resume != "auto":
        return Path(args.resume)
    existing = [p for p in (paths["last"], paths["interrupt"]) if p.exists()]
    if not existing:
        print("resume auto: no SFT checkpoint; using --init")
        return None
    chosen = max(existing, key=lambda p: p.stat().st_mtime)
    print(f"resume auto: {chosen}")
    return chosen


def checkpoint_config(
    ckpt: dict, vocab: int, seq_len: int, source: Path
) -> ModelConfig:
    try:
        cfg = ModelConfig.from_dict(ckpt["config"])
    except KeyError as exc:
        raise SystemExit(f"{source}: checkpoint has no model config") from exc
    if cfg.vocab_size != vocab:
        raise SystemExit(
            f"{source}: checkpoint vocab {cfg.vocab_size} != tokenizer vocab {vocab}"
        )
    cfg.max_seq_len = max(cfg.max_seq_len, seq_len)
    return cfg


def clean_state_dict(ckpt: dict, source: Path) -> dict:
    state = ckpt.get("model")
    if not isinstance(state, dict):
        raise SystemExit(f"{source}: checkpoint has no model state")
    return {
        k.removeprefix("_orig_mod.").removeprefix("module."): v
        for k, v in state.items()
    }


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    if bool(args.train_cache) != bool(args.val_cache):
        raise SystemExit("--train_cache and --val_cache must be provided together")
    if args.train_cache is not None:
        train_ids, train_labels, train_stats, vocab = load_cache(args.train_cache)
        val_ids, val_labels, val_stats, val_vocab = load_cache(args.val_cache)
        if val_vocab != vocab:
            raise SystemExit("train/val cache vocab mismatch")
        train_stream = PackedSFTStream.from_arrays(
            train_ids, train_labels, args.seq_len
        )
        val_stream = PackedSFTStream.from_arrays(val_ids, val_labels, args.seq_len)
        del train_ids, train_labels, val_ids, val_labels
        tokenizer_desc = f"cache {args.train_cache}"
    else:
        tok, vocab = load_tokenizer(args.tokenizer)
        train_examples, train_stats = load_examples(args.train_file, tok, args.seed)
        val_examples, val_stats = load_examples(args.val_file, tok, None)
        train_stream = PackedSFTStream(train_examples, args.seq_len)
        val_stream = PackedSFTStream(val_examples, args.seq_len)
        del train_examples, val_examples, tok
        tokenizer_desc = str(args.tokenizer)
    gc.collect()

    tokens_per_step = args.batch * args.grad_accum * args.seq_len
    steps_per_epoch = epoch_window_steps(
        train_stream.tokens, args.seq_len, tokens_per_step
    )
    if args.steps == 0:
        args.steps = args.epochs * steps_per_epoch

    paths = checkpoint_paths(args.out)
    resume_path = pick_resume(args, paths)
    start_step, best_ce = 0, float("inf")
    sampler = EpochWindowSampler(train_stream, args.seed)

    if resume_path is not None:
        ckpt = load_checkpoint(resume_path)
        if int(ckpt.get("seq_len", -1)) != args.seq_len:
            raise SystemExit(
                f"{resume_path}: seq_len {ckpt.get('seq_len')} != {args.seq_len}"
            )
        if int(ckpt.get("train_tokens", -1)) != train_stats.tokens:
            raise SystemExit(
                f"{resume_path}: train token count changed; use a new --out"
            )
        if int((ckpt.get("args") or {}).get("seed", args.seed)) != args.seed:
            raise SystemExit(f"{resume_path}: seed changed; use a new --out")
        if (
            bool((ckpt.get("args") or {}).get("freeze_router", False))
            != args.freeze_router
        ):
            raise SystemExit(f"{resume_path}: freeze_router changed; use a new --out")
        cfg = checkpoint_config(ckpt, vocab, args.seq_len, resume_path)
        raw_model = MetaModel(cfg)
        raw_model.load_state_dict(clean_state_dict(ckpt, resume_path), strict=True)
        raw_model.to(args.device)
        if args.freeze_router:
            for name, param in raw_model.named_parameters():
                if name.startswith("layer_router."):
                    param.requires_grad_(False)
        raw_model.grad_checkpointing = args.grad_checkpoint
        optimizer = build_optimizer(raw_model, args)
        optimizer.load_state_dict(ckpt["optimizer"])
        sampler.load_state(ckpt["numpy_rng"])
        start_step = int(ckpt.get("step", 0))
        best_ce = float(ckpt.get("best_ce", float("inf")))
        torch.set_rng_state(ckpt["torch_rng"])
        if args.device.type == "cuda" and "cuda_rng" in ckpt:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        print(
            f"resumed  : {resume_path} at step {start_step} "
            f"(optimizer/sampler restored, best CE {best_ce:.4f})"
        )
        del ckpt
    else:
        init_path = None if args.init in (None, "", "none") else Path(args.init)
        if init_path is not None:
            ckpt = load_checkpoint(init_path)
            cfg = checkpoint_config(ckpt, vocab, args.seq_len, init_path)
            raw_model = MetaModel(cfg)
            raw_model.load_state_dict(clean_state_dict(ckpt, init_path), strict=True)
            print(f"init     : weights only from {init_path}; optimizer reset")
            del ckpt, cfg
        else:
            if not args.allow_random_init:
                raise SystemExit("--init none requires --allow_random_init")
            cfg = ModelConfig(
                vocab_size=vocab,
                d_model=args.d_model,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
                n_experts=args.n_experts,
                top_k=args.top_k,
                max_seq_len=args.max_seq_len or args.seq_len,
                moe_ratio=args.moe_ratio,
                moe_aux_coef=args.moe_aux,
                layer_hops=args.layer_hops or None,
                layer_router_temperature=args.layer_temp,
                layer_router_input=args.layer_router_input,
                layer_gumbel=not args.no_layer_gumbel,
                layer_aux_coef=args.layer_aux,
                layer_self_coef=args.layer_self,
                layer_reuse_coef=args.layer_reuse,
                layer_reuse_alpha=args.layer_reuse_alpha,
                anchor_layers=parse_int_tuple(args.anchor_layers),
                anchor_after_hops=parse_int_tuple(args.anchor_after_hops) or None,
            )
            raw_model = MetaModel(cfg)
            print("init     : random weights (smoke mode)")
        raw_model.to(args.device)
        if args.freeze_router:
            for name, param in raw_model.named_parameters():
                if name.startswith("layer_router."):
                    param.requires_grad_(False)
        raw_model.grad_checkpointing = args.grad_checkpoint
        optimizer = build_optimizer(raw_model, args)
    gc.collect()

    metrics_path = args.out.parent / f"{args.out.name}_metrics.jsonl"
    if resume_path is None:
        existing = [p for p in paths.values() if p.exists()]
        if existing or metrics_path.exists():
            raise SystemExit(
                f"output already exists: {existing[0] if existing else metrics_path}; "
                "choose a new --out or use --resume auto"
            )

    n_params = sum(p.numel() for p in raw_model.parameters())
    n_trainable = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    print(f"meta     : {tokenizer_desc} vocab {vocab:,}")
    print(
        f"train    : {train_stats.chats:,} chats | {train_stats.tokens:,} tokens | "
        f"assistant {train_stats.assistant_tokens:,} "
        f"({train_stats.assistant_tokens / train_stats.tokens:.1%}) | "
        f"max chat {train_stats.max_chat_tokens}"
    )
    print(
        f"val      : {val_stats.chats:,} chats | {val_stats.tokens:,} tokens | "
        f"assistant {val_stats.assistant_tokens:,}"
    )
    print(
        f"schedule : {args.steps} steps x {tokens_per_step:,} tokens = "
        f"{args.steps * tokens_per_step:,} tokens | {args.epochs} epochs | "
        f"lr {args.lr:g} -> {args.min_lr:g} | warmup {args.warmup}"
    )
    print(
        f"model    : total {n_params:,} | trainable {n_trainable:,} | "
        f"D={raw_model.cfg.d_model} H={raw_model.cfg.n_heads} "
        f"L={raw_model.cfg.n_layers} E={raw_model.cfg.n_experts} "
        f"K={raw_model.cfg.top_k} hops={raw_model.cfg.layer_hops} "
        f"anchors={list(raw_model.cfg.anchor_layers)} "
        f"execs={raw_model.cfg.total_layer_executions}"
    )

    append_metrics(
        metrics_path,
        {
            "event": "start",
            "stage": "sft",
            "init": None if resume_path else str(args.init),
            "resume": None if resume_path is None else str(resume_path),
            "tokenizer": tokenizer_desc,
            "train_cache": None if args.train_cache is None else str(args.train_cache),
            "val_cache": None if args.val_cache is None else str(args.val_cache),
            "vocab_size": vocab,
            "train_chats": train_stats.chats,
            "val_chats": val_stats.chats,
            "train_tokens": train_stats.tokens,
            "val_tokens": val_stats.tokens,
            "assistant_tokens": train_stats.assistant_tokens,
            "assistant_fraction": train_stats.assistant_tokens / train_stats.tokens,
            "seq_len": args.seq_len,
            "tokens_per_step": tokens_per_step,
            "steps_per_epoch": steps_per_epoch,
            "steps": args.steps,
            "epochs": args.epochs,
            "seed": args.seed,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "warmup": args.warmup,
            "params_total": n_params,
            "params_trainable": n_trainable,
            "config": raw_model.cfg.to_dict(),
        },
    )

    if args.eval_windows and args.eval_windows < len(val_stream.starts):
        idx = np.linspace(
            0, len(val_stream.starts) - 1, args.eval_windows, dtype=np.int64
        )
        val_offsets = val_stream.starts[idx]
    else:
        val_offsets = val_stream.starts

    if start_step >= args.steps:
        print(f"nothing to do: checkpoint is already at step {start_step}")
        return 0

    raw_model.train()
    stop_path = Path(str(args.out) + ".STOP")
    last_log_time = time.perf_counter()
    last_log_step = start_step
    last_completed = start_step
    interrupted = False
    run_start = time.perf_counter()

    try:
        for step in range(start_step, args.steps):
            lr = learning_rate(step, args)
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_scale", 1.0)
            optimizer.zero_grad(set_to_none=True)
            ce_sum = aux_sum = 0.0
            route_sums: dict = {}
            valid_tokens = 0
            for _ in range(args.grad_accum):
                offsets = sampler.batch(args.batch)
                ids, labels = train_stream.batch(offsets)
                ids = ids.to(args.device, non_blocking=True)
                labels = labels.to(args.device, non_blocking=True)
                with autocast(args.device, args.use_bf16):
                    loss, ce, aux, n_valid, metrics = sft_forward(
                        raw_model, ids, labels, args.aux_scale
                    )
                (loss / args.grad_accum).backward()
                ce_sum += float(ce) * n_valid
                aux_sum += float(aux) * n_valid
                accumulate_route_metrics(route_sums, metrics, n_valid)
                valid_tokens += n_valid

            grad_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(), args.clip
            )
            optimizer.step()
            completed = step + 1
            last_completed = completed
            ce_mean = ce_sum / valid_tokens
            aux_mean = aux_sum / valid_tokens
            route_mean = finalize_route_metrics(route_sums, valid_tokens)

            if args.log_every > 0 and (
                completed % args.log_every == 0 or completed == args.steps
            ):
                now = time.perf_counter()
                elapsed = max(now - last_log_time, 1e-9)
                tok_s = (completed - last_log_step) * tokens_per_step / elapsed
                memory = (
                    torch.cuda.max_memory_allocated() / 2**20
                    if args.device.type == "cuda"
                    else 0.0
                )
                print(
                    f"step {completed:>6}/{args.steps} | lr {lr:.2e} | "
                    f"loss {ce_mean + aux_mean:.4f} ce {ce_mean:.4f} "
                    f"aux {aux_mean:.4f} | assistant {valid_tokens:,} | "
                    f"gnorm {float(grad_norm):.2f} | "
                    f"{tok_s / 1000:.1f}k tok/s | {memory:.0f} MiB"
                )
                print(format_route_metrics(route_mean))
                append_metrics(
                    metrics_path,
                    {
                        "event": "train",
                        "step": completed,
                        "lr": lr,
                        "loss": ce_mean + aux_mean,
                        "ce": ce_mean,
                        "aux": aux_mean,
                        "assistant_tokens": valid_tokens,
                        "grad_norm": float(grad_norm),
                        "tok_s": tok_s,
                        "cuda_mib": memory,
                        "elapsed_s": now - run_start,
                        "route": route_metrics_to_dict(route_mean),
                    },
                )
                last_log_time, last_log_step = now, completed

            if args.stop_at and completed >= args.stop_at:
                print(f"stop_at  : {args.stop_at} reached")
                interrupted = True
                break
            if stop_path.exists():
                print(f"stop     : {stop_path} exists")
                interrupted = True
                break

            should_eval = completed == args.steps or (
                args.eval_every > 0 and completed % args.eval_every == 0
            )
            if not should_eval:
                continue

            val_loss, val_ce, val_aux, val_tokens, val_route = evaluate(
                raw_model,
                val_stream,
                val_offsets,
                args.batch,
                args.device,
                args.use_bf16,
                args.aux_scale,
            )
            print(
                f"eval  {completed:>6}/{args.steps} | loss {val_loss:.4f} "
                f"ce {val_ce:.4f} aux {val_aux:.4f} | "
                f"assistant {val_tokens:,}"
            )
            print(format_route_metrics(val_route))
            append_metrics(
                metrics_path,
                {
                    "event": "eval",
                    "step": completed,
                    "val_loss": val_loss,
                    "val_ce": val_ce,
                    "val_aux": val_aux,
                    "assistant_tokens": val_tokens,
                    "elapsed_s": time.perf_counter() - run_start,
                    "route": route_metrics_to_dict(val_route),
                },
            )
            if val_ce < best_ce:
                best_ce = val_ce
                save_checkpoint(
                    paths["best"],
                    raw_model,
                    optimizer,
                    raw_model.cfg,
                    args,
                    completed,
                    best_ce,
                    sampler,
                    train_stats,
                    val_stats,
                )
                print(f"       saved best -> {paths['best']}")
            if completed < args.steps:
                save_checkpoint(
                    paths["last"],
                    raw_model,
                    optimizer,
                    raw_model.cfg,
                    args,
                    completed,
                    best_ce,
                    sampler,
                    train_stats,
                    val_stats,
                )
            last_log_time, last_log_step = time.perf_counter(), completed
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted: saving checkpoint ...")

    if interrupted:
        save_checkpoint(
            paths["interrupt"],
            raw_model,
            optimizer,
            raw_model.cfg,
            args,
            last_completed,
            best_ce,
            sampler,
            train_stats,
            val_stats,
        )
        print(f"saved    : {paths['interrupt']}")
        return 130

    save_checkpoint(
        paths["last"],
        raw_model,
        optimizer,
        raw_model.cfg,
        args,
        args.steps,
        best_ce,
        sampler,
        train_stats,
        val_stats,
    )
    print(f"saved    : {paths['last']}")
    print(f"best ce  : {best_ce:.4f} -> {paths['best']}")
    print(f"metrics  : {metrics_path}")
    append_metrics(
        metrics_path,
        {
            "event": "summary",
            "stage": "sft",
            "best_ce": best_ce,
            "steps": args.steps,
            "epochs": args.epochs,
            "tokens_total": args.steps * tokens_per_step,
            "assistant_tokens_per_step": valid_tokens,
            "params_total": n_params,
            "params_trainable": n_trainable,
            "seed": args.seed,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
