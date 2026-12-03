#!/usr/bin/env python3
"""Wait for the V9 proxy, then launch the approved 10B base run in TCD."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8686"
ROOT = Path("/home/kxqandccx/yauntyours/MetaModel/v9")


def main() -> int:
    proxy_job = sys.argv[1]
    variant = sys.argv[2] if len(sys.argv) > 2 else "code_math_heavy"
    token = dict(
        line.strip().split("=", 1)
        for line in Path("/etc/tensorconsole/tcd.env").read_text().splitlines()
    )["TCD_TOKEN"]
    headers = {"Authorization": "Bearer " + token}

    if proxy_job != "none":
        request = urllib.request.Request(BASE + "/api/events?topics=job", headers=headers)
        terminal = {"succeeded", "failed", "stopped"}
        status = None
        with urllib.request.urlopen(request, timeout=3600) as response:
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip())
                if event.get("job_id") == proxy_job and event.get("status") in terminal:
                    status = event["status"]
                    break
        if status != "succeeded":
            raise SystemExit(f"proxy ended with {status!r}; V9-Base not launched")

    meta_path = ROOT / "corpora" / f"mix_v9_{variant}_meta.json"
    meta = json.loads(meta_path.read_text())
    if meta["splits"]["train"]["tokens"] != 10_000_000_000:
        raise SystemExit("V9 corpus is not exactly 10B tokens")
    if any(source["repeated_train_tokens"] for source in meta["sources"]):
        raise SystemExit("V9 corpus contains repeated training tokens")

    output = "checkpoints/v9_base_d1024_n7"
    if (ROOT / f"{output}.pt").exists():
        raise SystemExit("V9-Base output already exists")
    for stop in (ROOT / "checkpoints").glob("v9_base_d1024_n7*.STOP"):
        stop.unlink()

    body = {
        "project_id": "metamodel-v9",
        "type": "train",
        "title": "V9-Base 10B D1024 N7",
        "params": {
            "force": True,
            "script": "train.py",
            "python": str(ROOT / "tcd_python_rank.sh"),
            "cwd": str(ROOT),
            "out": output,
            "gpus": "0,1,3",
            "launcher": "ddp",
            "master_port": "29731",
            "args": (
                f"--meta /app/v9/corpora/mix_v9_{variant}_meta.json "
                "--init none --resume none --d_model 1024 --n_heads 8 "
                "--n_layers 7 --n_experts 8 --top_k 2 --moe_ratio 4 "
                "--seq_len 8192 --max_seq_len 8192 --batch 1 --grad_accum 4 "
                "--steps 101726 --warmup 2000 --lr 1e-4 --min_lr 1e-5 "
                "--clip 0.5 --router_lr_scale 0.01 --router_freeze_steps 1000 "
                "--ademamix_alpha 4 --ademamix_beta3 0.999 "
                "--ademamix_alpha_warmup 2000 --ademamix_beta3_warmup 2000 "
                "--eval_every 1000 --eval_batches 8 --layer_hops 6 "
                "--anchor_layers 0,3,6 --anchor_after_hops 0,3,6 "
                "--layer_aux 0.05 --layer_self 0.05 --layer_reuse 0.05 "
                "--layer_reuse_alpha 1.0 --device cuda --dtype bf16 "
                "--grad_checkpoint --log_every 100 --probe_grad_every 500 "
                f"--seed 2029 --out /app/v9/{output}"
            ),
        },
    }
    request = urllib.request.Request(
        BASE + "/api/jobs",
        data=json.dumps(body).encode(),
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request) as response:
        record = json.load(response)
    print(record["id"], record["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
