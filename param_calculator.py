#!/usr/bin/env python3
"""Calculate MetaModel physical, active-compute and conservative equivalent sizes.

With ``--ckpt`` the composition is measured from the checkpoint's state dict
instead of the closed-form formula; the formula is still evaluated and compared
against the measured totals as a sanity check.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch

from model import MetaModel, ModelConfig
from train import parse_int_tuple

EXPERT_RE = re.compile(r"^layers\.(\d+)\.moe\.experts\.(\d+)\.")
LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
BUCKETS = (
    "embedding_tied_head",
    "inter_layer_router",
    "attention",
    "layer_norms",
    "moe_experts",
    "shared_ffn",
    "moe_routers",
    "head_norm",
    "other",
)


def classify(name: str) -> tuple[str, Optional[int], Optional[int]]:
    """Map a parameter name to (bucket, layer index, expert index)."""
    match = EXPERT_RE.match(name)
    if match:
        return "moe_experts", int(match.group(1)), int(match.group(2))
    match = LAYER_RE.match(name)
    if match:
        layer, rest = int(match.group(1)), match.group(2)
        if rest.startswith("global_attn."):
            return "attention", layer, None
        if rest.startswith("ffn."):
            return "shared_ffn", layer, None
        if rest.startswith("moe.gate") or rest.startswith("moe.down_gate"):
            return "moe_routers", layer, None
        if rest.startswith("norm"):
            return "layer_norms", layer, None
        return "other", layer, None
    if name.startswith("layer_router."):
        return "inter_layer_router", None, None
    if name == "embedding.weight":
        return "embedding_tied_head", None, None
    if name == "head_norm.weight":
        return "head_norm", None, None
    return "other", None, None


def measure_checkpoint(path: Path) -> dict:
    """Read a checkpoint and group every trainable tensor by role."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if "config" not in ckpt or "model" not in ckpt:
        raise SystemExit(f"{path}: not a MetaModel checkpoint")
    cfg = ModelConfig.from_dict(ckpt["config"])

    reference = MetaModel(cfg)
    param_names = {name for name, _ in reference.named_parameters()}
    buffer_names = {name for name, _ in reference.named_buffers()}
    state = {
        key.removeprefix("_orig_mod.").removeprefix("module."): value
        for key, value in ckpt["model"].items()
    }
    missing = sorted(param_names - set(state))
    unexpected = sorted(set(state) - param_names - buffer_names)
    buffers = sum(state[name].numel() for name in buffer_names if name in state)

    totals: dict[str, int] = defaultdict(int)
    per_layer: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    experts: dict[int, dict[int, int]] = defaultdict(dict)
    for name, tensor in state.items():
        if name in buffer_names:
            continue
        if name not in param_names:
            continue
        bucket, layer, expert = classify(name)
        count = tensor.numel()
        totals[bucket] += count
        if layer is not None:
            per_layer[layer][bucket] += count
        if bucket == "moe_experts" and layer is not None and expert is not None:
            experts[layer][expert] = experts[layer].get(expert, 0) + count

    return {
        "path": str(path),
        "step": ckpt.get("step"),
        "best_val": ckpt.get("best_val"),
        "config": cfg,
        "tensors": len(state),
        "buffer_params": buffers,
        "missing": missing,
        "unexpected": unexpected,
        "totals": dict(totals),
        "per_layer": {k: dict(v) for k, v in per_layer.items()},
        "experts": {k: dict(v) for k, v in experts.items()},
    }


def summarize_measured(measured: dict, weight_bytes: int = 2) -> dict:
    """Derive physical / active / equivalent counts from measured tensors.

    Semantics follow ``calculate``: the active matrix excludes routers and
    norms, "with tied head" adds the embedding matmul, and router FLOPs are
    approximated by router parameter counts (the formula counts actual
    per-position router computes, so the two differ slightly).
    """
    cfg = measured["config"]
    totals = measured["totals"]
    physical = sum(totals.values())
    expert_total = totals.get("moe_experts", 0)
    embedding = totals.get("embedding_tied_head", 0)

    active_matrix = 0
    active_experts = 0.0
    equivalent = physical - expert_total
    layer_executions = 0
    for layer, component in measured["per_layer"].items():
        active_matrix += component.get("attention", 0) + component.get("shared_ffn", 0)
        storage = sum(measured["experts"].get(layer, {}).values())
        experts_in_layer = len(measured["experts"].get(layer, {}))
        if experts_in_layer:
            active_experts += storage * min(cfg.top_k, experts_in_layer) / experts_in_layer
            equivalent += experts_in_layer * storage
        layer_executions += 1

    active_matrix += round(active_experts)
    small_ops = (
        totals.get("layer_norms", 0)
        + totals.get("moe_routers", 0)
        + totals.get("inter_layer_router", 0)
        + totals.get("head_norm", 0)
    )
    active_with_head = active_matrix + embedding
    matmul = active_matrix + totals.get("moe_routers", 0) + totals.get("inter_layer_router", 0) + embedding

    experts_per_layer = {
        layer: len(v) for layer, v in sorted(measured["experts"].items())
    }
    uniform = len(set(experts_per_layer.values())) <= 1

    return {
        "physical_total": physical,
        "decoder": physical - embedding - totals.get("head_norm", 0),
        "components": {k: totals.get(k, 0) for k in BUCKETS},
        "component_fractions": {
            k: totals.get(k, 0) / physical for k in BUCKETS if totals.get(k, 0)
        },
        "layer_executions": layer_executions,
        "experts_per_layer": experts_per_layer,
        "experts_uniform": uniform,
        "active": {
            "matrix_decoder_only": int(active_matrix),
            "small_ops_total": int(small_ops),
            "decoder_total": int(active_matrix + small_ops),
            "with_tied_head": int(active_with_head),
            "linear_multiply_adds": int(matmul),
            "approx_linear_flops": 2 * int(matmul),
            "activated_fraction_of_physical": (active_matrix + small_ops) / physical,
        },
        "equivalent": {
            "total": int(equivalent),
            "total_over_physical": equivalent / physical,
            "moa_equivalent_experts_per_layer": cfg.n_experts**2,
        },
        "weight_memory_bytes": physical * weight_bytes,
    }


def print_measured(measured: dict, summary: dict) -> None:
    labels = {
        "embedding_tied_head": "tied embedding/head",
        "inter_layer_router": "inter-layer router",
        "attention": "attention",
        "layer_norms": "layer norms",
        "moe_experts": "MoA expert storage",
        "shared_ffn": "shared FFN",
        "moe_routers": "MoA routers",
        "head_norm": "head norm",
        "other": "unclassified",
    }
    print("\nMeasured from checkpoint")
    print(f"  path                  {measured['path']}")
    print(
        f"  step / best_val       {measured['step']} / "
        f"{measured['best_val'] if measured['best_val'] is None else round(float(measured['best_val']), 4)}"
    )
    print(
        f"  tensors               {measured['tensors']} "
        f"(buffers {measured['buffer_params']:,} values excluded)"
    )
    if measured["missing"] or measured["unexpected"]:
        print(f"  missing               {len(measured['missing'])}: {measured['missing'][:3]}")
        print(f"  unexpected            {len(measured['unexpected'])}: {measured['unexpected'][:3]}")
    else:
        print("  state dict            matches model.named_parameters() exactly")

    print("\nPhysical parameters (measured)")
    print(f"  total                 {format_number(summary['physical_total'])}")
    print(f"  decoder               {format_number(summary['decoder'])}")
    for key in BUCKETS:
        value = summary["components"].get(key, 0)
        if not value:
            continue
        share = summary["component_fractions"].get(key, 0.0)
        print(f"    {labels[key]:<20} {format_number(value):>14} {share * 100:6.2f}%")
    print(f"  weight memory         {summary['weight_memory_bytes'] / 2**30:.2f} GiB")

    active = summary["active"]
    print("\nActive compute parameters per token (measured)")
    print(f"  layer executions      {summary['layer_executions']}")
    per_layer = summary["experts_per_layer"]
    if summary["experts_uniform"] and per_layer:
        print(
            f"  experts per layer     {next(iter(per_layer.values()))} "
            f"(uniform across {len(per_layer)} layers)"
        )
    else:
        print(
            "  experts per layer     "
            + ", ".join(f"L{k}:{v}" for k, v in per_layer.items())
        )
    print(f"  {'decoder matrix':<24}{format_number(active['matrix_decoder_only'])}")
    print(f"  {'small ops (norm/route)':<24}{format_number(active['small_ops_total'])}")
    print(f"  {'decoder total':<24}{format_number(active['decoder_total'])}")
    print(f"  {'with tied head':<24}{format_number(active['with_tied_head'])}")
    print(
        f"  {'activated fraction':<24}"
        f"{active['activated_fraction_of_physical'] * 100:.2f}% of physical"
    )
    print(f"  {'approx. linear FLOPs':<24}{format_number(active['approx_linear_flops'])}")
    print("  router FLOPs are approximated by router parameter counts")

    equivalent = summary["equivalent"]
    print("\nConservative equivalent capacity (measured)")
    print(f"  equivalent total      {format_number(equivalent['total'])}")
    print(f"  equivalent / physical {equivalent['total_over_physical']:.3f}x")
    print(f"  active pairs/token    k^2 = {measured['config'].top_k ** 2}")
    print("  E^2 is a corpus-level pair count; it is not a parameter count")


def calculate(cfg: ModelConfig, weight_bytes: int = 2) -> dict:
    d = cfg.d_model
    h = cfg.moe_hidden
    n = cfg.n_layers
    e = cfg.n_experts
    k = cfg.top_k
    v = cfg.vocab_size
    executions = cfg.total_layer_executions
    routed_layer_executions = (
        0 if cfg.static_layers else cfg.num_routed_blocks * cfg.layers_per_routed_block
    )
    anchor_executions = 0 if cfg.static_layers else len(cfg.anchor_layers)

    attention = 4 * d * d
    layer_norms = 3 * d
    expert_full = 3 * d * h
    expert_storage = e * expert_full
    shared_ffn = expert_full
    moe_routers = (d + h) * e + 2 * e
    moe_router_weights = (d + h) * e
    layer_total = attention + layer_norms + expert_storage + shared_ffn + moe_routers
    layer_active_matrix = attention + k * expert_full + shared_ffn
    layer_active_all = layer_active_matrix + layer_norms + moe_routers

    inter_layer_router = (
        d * n + n + (n + 1) * d + (n + 1) * n
        + cfg.layers_per_routed_block * d
        + (cfg.num_routed_blocks * d if cfg.num_routed_blocks > 1 else 0)
    )
    router_compute_per_position = d * n + d + n
    router_positions = (
        0
        if cfg.static_layers
        else cfg.num_routed_blocks * cfg.layers_per_routed_block
    )
    embedding = v * d
    head_norm = d

    physical_decoder = n * layer_total + inter_layer_router
    physical_total = embedding + head_norm + physical_decoder
    physical_components = {
        "embedding_tied_head": embedding,
        "inter_layer_router": inter_layer_router,
        "attention": n * attention,
        "layer_norms": n * layer_norms,
        "moe_expert_storage": n * expert_storage,
        "shared_ffn": n * shared_ffn,
        "moe_routers": n * moe_routers,
        "head_norm": head_norm,
    }
    component_fractions = {
        name: value / physical_total for name, value in physical_components.items()
    }
    active_matrix = executions * layer_active_matrix
    active_with_head_matrix = active_matrix + embedding
    active_compute_all = (
        executions * layer_active_all
        + router_positions * router_compute_per_position
        + embedding
    )
    linear_multiply_adds = (
        executions * (layer_active_matrix + moe_router_weights)
        + router_positions * d * n
        + embedding
    )

    equivalent_experts = e * e
    equivalent_layer_total = (
        attention
        + layer_norms
        + equivalent_experts * expert_full
        + shared_ffn
        + moe_routers
    )
    equivalent_decoder = n * equivalent_layer_total + inter_layer_router
    equivalent_total = embedding + head_norm + equivalent_decoder

    if cfg.static_layers:
        layer_path_upper_bound = 1
    else:
        layer_path_upper_bound = (
            math.factorial(cfg.layers_per_routed_block) ** cfg.num_routed_blocks
        )

    return {
        "config": asdict(cfg),
        "physical": {
            "total": physical_total,
            "decoder": physical_decoder,
            "embedding_tied_head": embedding,
            "inter_layer_router": inter_layer_router,
            "attention": n * attention,
            "layer_norms": n * layer_norms,
            "moe_expert_storage": n * expert_storage,
            "shared_ffn": n * shared_ffn,
            "moe_routers": n * moe_routers,
            "head_norm": head_norm,
            "component_fractions": component_fractions,
            "weight_memory_bytes": physical_total * weight_bytes,
        },
        "active_compute_per_token": {
            "layer_executions": executions,
            "routed_layer_executions": routed_layer_executions,
            "routed_blocks": 0 if cfg.static_layers else cfg.num_routed_blocks,
            "router_positions": router_positions,
            "anchor_executions": anchor_executions,
            "matrix_decoder_only": active_matrix,
            "matrix_with_tied_head": active_with_head_matrix,
            "all_linear_and_small_ops": active_compute_all,
            "linear_multiply_adds": linear_multiply_adds,
            "approx_linear_flops": 2 * linear_multiply_adds,
        },
        "conservative_equivalent": {
            "moa_equivalent_experts_per_layer": equivalent_experts,
            "moa_active_pair_paths_per_token": k * k,
            "moa_total_pair_paths": e * e,
            "moa_capacity_multiplier_vs_physical_experts": e,
            "total": equivalent_total,
            "decoder": equivalent_decoder,
            "total_over_physical": equivalent_total / physical_total,
            "layer_path_upper_bound": layer_path_upper_bound,
            "notes": [
                "MoA equivalent capacity uses the project's E^2 up/down expert-pair convention.",
        "E^2 is a corpus-level pair count per layer; a single token activates k^2 pairs.",
        "The E^2 multiplier is a capacity convention, not a parameter count: pairs share the E up and E down projections.",
                "The equivalent total counts each physical layer once; it does not multiply parameters by the MoL path bound.",
                "The MoL path bound is (N!)^R for learned permutations of each routed block, not a parameter multiplier.",
                "Active compute counts the executed top-k up/down matrices, shared FFN, attention, routers and tied output head.",
                "The head_norm runs before the tied head on every forward; its D weights "
                "are counted as physical capacity only.",
            ],
        },
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="read config and parameter composition from a .pt checkpoint "
        "(architecture flags are ignored)",
    )
    p.add_argument("--vocab-size", type=int, default=64000)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=10)
    p.add_argument("--n-experts", type=int, default=8)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--moe-ratio", type=int, default=2)
    p.add_argument("--layer-hops", type=int, default=20)
    p.add_argument("--num-routed-blocks", type=int, default=1)
    p.add_argument("--no-auto-anchor", action="store_true")
    p.add_argument("--anchor-layers", type=str, default="")
    p.add_argument("--anchor-after-hops", type=str, default="")
    p.add_argument("--static", action="store_true")
    p.add_argument(
        "--weight-bytes",
        type=int,
        choices=(2, 4),
        default=2,
        help="bytes per stored weight; excludes optimizer states and activations",
    )
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p.add_argument(
        "--verify-model",
        action="store_true",
        help="instantiate MetaModel and verify the physical parameter formula",
    )
    return p


def format_number(value: int) -> str:
    return f"{value:,}"


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    measured = None
    summary = None
    if args.ckpt is not None:
        measured = measure_checkpoint(args.ckpt)
        cfg = measured["config"]
    else:
        cfg = ModelConfig(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            n_experts=args.n_experts,
            top_k=args.top_k,
            moe_ratio=args.moe_ratio,
            layer_hops=args.layer_hops,
            auto_anchor_layers=not args.no_auto_anchor,
            num_routed_blocks=args.num_routed_blocks,
            anchor_layers=parse_int_tuple(args.anchor_layers),
            anchor_after_hops=parse_int_tuple(args.anchor_after_hops) or None,
            static_layers=args.static,
        )
    result = calculate(cfg, args.weight_bytes)
    if measured is not None:
        summary = summarize_measured(measured, args.weight_bytes)
        result["measured"] = {
            **summary,
            "path": measured["path"],
            "step": measured["step"],
            "best_val": measured["best_val"],
            "tensors": measured["tensors"],
            "buffer_params": measured["buffer_params"],
            "missing": measured["missing"],
            "unexpected": measured["unexpected"],
            "formula_vs_measured_delta": summary["physical_total"]
            - result["physical"]["total"],
        }
    if args.verify_model:
        model = MetaModel(cfg)
        actual = model.num_parameters()
        expected = result["physical"]["total"]
        if actual != expected:
            raise SystemExit(
                f"physical parameter mismatch: formula={expected:,}, model={actual:,}"
            )
        result["physical"]["model_verified"] = True

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    physical = result["physical"]
    active = result["active_compute_per_token"]
    equivalent = result["conservative_equivalent"]
    print("MetaModel parameter calculator")
    print(
        f"config: D={cfg.d_model}, H={cfg.n_heads}, N={cfg.n_layers}, "
        f"E={cfg.n_experts}, K={cfg.top_k}, expert_hidden={cfg.moe_hidden}, "
        f"vocab={cfg.vocab_size}"
    )
    print(
        f"execution: routed_blocks={active['routed_blocks']}, "
        f"router_positions={active['router_positions']}, "
        f"routed_layer_executions={active['routed_layer_executions']}, "
        f"anchors={list(cfg.anchor_layers)}, total={cfg.total_layer_executions}"
    )
    print("\nPhysical parameters")
    print(f"  total                 {format_number(physical['total'])}")
    print(f"  decoder               {format_number(physical['decoder'])}")
    print(f"  tied embedding/head   {format_number(physical['embedding_tied_head'])}")
    print(f"  inter-layer router    {format_number(physical['inter_layer_router'])}")
    print("  component shares")
    component_labels = (
        ("embedding_tied_head", "tied embedding/head"),
        ("inter_layer_router", "inter-layer router"),
        ("attention", "attention"),
        ("layer_norms", "layer norms"),
        ("moe_expert_storage", "MoA expert storage"),
        ("shared_ffn", "shared FFN"),
        ("moe_routers", "MoA routers"),
        ("head_norm", "head norm"),
    )
    for key, label in component_labels:
        print(
            f"    {label:<20} {format_number(physical[key]):>14} "
            f"{physical['component_fractions'][key] * 100:6.2f}%"
        )
    print(f"  weight memory         {physical['weight_memory_bytes'] / 2**30:.2f} GiB")
    print("\nActive compute parameters per token")
    print(f"  decoder matrix        {format_number(active['matrix_decoder_only'])}")
    print(f"  with tied head        {format_number(active['matrix_with_tied_head'])}")
    print(
        f"  all linear/small ops  {format_number(active['all_linear_and_small_ops'])}"
    )
    print(f"  approx. linear FLOPs  {format_number(active['approx_linear_flops'])}")
    print("\nConservative equivalent capacity")
    print(
        f"  MoA expert pairs      {format_number(equivalent['moa_equivalent_experts_per_layer'])} per layer"
    )
    print(f"  equivalent total      {format_number(equivalent['total'])}")
    print(f"  equivalent / physical {equivalent['total_over_physical']:.3f}x")
    print(f"  active pairs/token    k^2 = {equivalent['moa_active_pair_paths_per_token']}")
    print(
        f"  MoL path upper bound  {format_number(equivalent['layer_path_upper_bound'])}"
    )
    print(
        "  note: E^2 counts up/down expert pairs; the MoL path bound is not a parameter multiplier."
    )
    if args.verify_model:
        print("  model verification     passed")
    if measured is not None:
        print_measured(measured, summary)
        print("\nFormula vs measured (sanity check)")
        print(f"  {'':<14}{'formula':>16}{'measured':>16}{'delta':>10}")
        pairs = (
            ("physical", physical["total"], summary["physical_total"]),
            (
                "active matrix",
                active["matrix_decoder_only"],
                summary["active"]["matrix_decoder_only"],
            ),
            (
                "with tied head",
                active["matrix_with_tied_head"],
                summary["active"]["with_tied_head"],
            ),
        )
        for label, formula_value, measured_value in pairs:
            print(
                f"  {label:<14}{format_number(formula_value):>16}"
                f"{format_number(measured_value):>16}"
                f"{format_number(measured_value - formula_value):>10}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
