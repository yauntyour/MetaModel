# Archived checkpoints

These are the Minimind meta checkpoints kept as training bases.  The current
`model.py` uses full-sequence softmax attention, one expanded Mix-of-Active
(MoA) block with 8 experts, a sparse inter-layer router and a shared FFN.
Checkpoints load through `train.py --base`: exact name+shape matches are
copied, expanded MoA router rows are partially copied, and everything else is
skipped.

| file | architecture | step | best val | tensors | params |
| --- | --- | ---: | ---: | ---: | ---: |
| `Meta-V2.pt` | shared FFN, paired MoE, softmax attention | 11000 | 3.3517 | 110 | 20,004,128 |
| `Meta-V3.pt` | shared FFN, MoA, softmax attention | 5526 | 3.1826 | 118 | 20,020,528 |

Training provenance:

- manifest: `datasets/cache/mix_bil3b_minimind_meta.json`
- architecture: `d_model=256, n_heads=4, n_layers=4, n_groups=4, n_experts=4, top_k=2, moe_ratio=4`
- format: `metamodel-torch-3`

`train.py` defaults to `Meta-V3.pt` as its base:

- it loads 78/114 tensors: embedding and head norm, every layer's
  `norm_global` / `global_attn`, `norm_moe`, the first four MoA experts,
  `norm_ffn` and the shared FFN;
- the base's 4-expert `moe.gate` / `moe.down_gate` rows are partially copied
  into the first four rows of the new 8-expert routers;
- the four added experts start with zero down projections; they are routable
  immediately and learn their down projections during training;
- the removed RT gate, group router and packed attention contribute 40 unused
  tensors; the other 36 model tensors are the new experts and the four
  inter-layer router tensors;
- the router is initialised to the original sequential path
  (entry -> 0 -> 1 -> 2 -> 3), so the base sees the same layer order at step 0;
- output defaults to `checkpoints/Meta-V7.pt` / `Meta-V7_best.pt`.

Because the routed-group branch is removed, `Meta-V3.pt` is only a partial
initialisation: the first validation loss is high and the new layout needs its
own training run.  Using `Meta-V2.pt` loads the same shared components but has
no MoA router/expert weights to transfer.  Both bases keep the trained shared
FFN; the FFN down projection is only zero-initialised when a base has no
matching tensor.  Archived on 2026-11-23.
