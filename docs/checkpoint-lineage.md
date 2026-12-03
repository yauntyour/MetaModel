# Cloud d512 checkpoints

Downloaded from `kxqandccx@100.89.5.123:~/yauntyours/MetaModel/checkpoints/`.

## V3 / seq-shuffled Hyper-Link

Directory: `cloud_v3_d512s10/`

| file | bytes | MD5 |
|---|---:|---|
| `metamodel_d512s10_l8k_seq_shuf_best.pt` | 2,219,539,747 | `ed3a89c133b9fba8f567394fc4d87b6c` |
| `metamodel_d512s10_l8k_seq_shuf.pt` | 2,219,529,826 | `a464ef5c61b3b1370583e020b12a16f0` |

- Architecture: chained Hyper-Link, D=512, H=8, S=10, G=8, E=8, K=2,
  moe_ratio=2, vocab 64,000, seq_len 8192.
- Step 98,778 / 98,778, best val 3.8622.
- **This is the code in the Docker image**, not the later parallel-Hyper-Link
  `model.py` that was left on the cloud host.  The image version is archived in
  `exps/_scratch/remote_src/image_model.py`.
- Local fixed-window check (32 × 2048 tokens): CE 3.8767 for both best and last.
- Used as `--init` for the V7 mainline.

## V2 / unshuffled Hyper-Link

Directory: `cloud_v2_d512s10/`

| file | bytes | MD5 |
|---|---:|---|
| `metamodel_py_d512s10_l8k_best.pt` | 2,219,528,533 | `bc9e7e32fdf9234e5bc930c3c17994ad` |
| `metamodel_py_d512s10_l8k.pt` | 2,219,522,068 | `222703c5fdc03347efefafea874aebd2` |

- Same architecture and token budget, but trained on the original unshuffled
  stream. Best val 5.1642, final val 5.2276.
- Kept as the older V2 base; V7 mainline uses V3 (seq-shuffled) because its
  validation loss is much lower.

## V7 base reuse

`train.py --init` loads every same-name/same-shape tensor from V3:

- 222 / 276 tensors, 169,134,672 parameters (91.44% of V7);
- embedding, all 10 `global_attn` / MoA / `norm_global` / `norm_moe` blocks;
- new in V7: `layer_router` (4 tensors), `moe.down_gate` (20), shared FFN
  (30), about 15.8M parameters;
- V3's 100 unusable tensors are the RT gate, group router and packed group
  attention of the old branch.

Because V3 is a chained Hyper-Link branch (RT gate + group attention + MoE +
global attention) and V7 is a sequential LayerRouter over attention→MoA→SEF,
the loaded weights are a **partial initialisation**, not a function-equivalent
drop-in.  The V7 step-0 CE is therefore still high; the mainline pretrain is
required to adapt the topology.
