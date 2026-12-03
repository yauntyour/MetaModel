#!/usr/bin/env python3
"""Wait for one TCD job, then submit the next V9 proxy variant."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8686"


def main() -> int:
    wait_job, variant, port = sys.argv[1:4]
    token = dict(
        line.strip().split("=", 1)
        for line in Path("/etc/tensorconsole/tcd.env").read_text().splitlines()
    )["TCD_TOKEN"]
    headers = {"Authorization": "Bearer " + token}

    request = urllib.request.Request(
        BASE + "/api/events?topics=job", headers=headers
    )
    terminal = {"succeeded", "failed", "stopped"}
    status = None
    with urllib.request.urlopen(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            event = json.loads(line[5:].strip())
            if event.get("job_id") == wait_job and event.get("status") in terminal:
                status = event["status"]
                break
    if status != "succeeded":
        raise SystemExit(f"upstream job ended with {status!r}; not submitting {variant}")

    body = {
        "project_id": "metamodel-v9",
        "type": "train",
        "title": f"V9 100M {variant}",
        "params": {
            "force": True,
            "script": "train.py",
            "python": "/home/kxqandccx/yauntyours/MetaModel/v9/tcd_python_rank.sh",
            "cwd": "/home/kxqandccx/yauntyours/MetaModel/v9",
            "out": f"checkpoints/proxy_{variant}_100m",
            "gpus": "1,3,5",
            "launcher": "ddp",
            "master_port": port,
            "args": (
                f"--meta /app/v9/corpora/mix_v9_{variant}_100m_100m_meta.json "
                "--init none --resume none --d_model 256 --n_heads 8 "
                "--n_layers 24 --n_experts 8 --top_k 2 --moe_ratio 4 "
                "--seq_len 8192 --max_seq_len 8192 --batch 2 --grad_accum 2 "
                "--steps 1018 --warmup 100 --lr 3e-4 --min_lr 3e-5 "
                "--ademamix_alpha_warmup 200 --ademamix_beta3_warmup 200 "
                "--eval_every 250 --eval_batches 8 --layer_hops 42 "
                "--anchor_layers 0,4,8,12,16,23 --device cuda --dtype bf16 "
                "--grad_checkpoint --log_every 25 --probe_grad_every 100 "
                f"--seed 2029 --out /app/v9/checkpoints/proxy_{variant}_100m"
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
