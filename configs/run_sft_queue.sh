#!/usr/bin/env bash
# Queue two v9 SFT runs (continue79 best, then final), each starting only when
# an L20 has enough free memory.  Runs on the cloud host; log in $LOG.
set -uo pipefail

BASE="http://127.0.0.1:8686"
TOKEN_FILE="$HOME/.tcd_token"
V9="$HOME/yauntyours/MetaModel/v9"
SUBMIT="$HOME/yauntyours/submit_job.py"
LOG="$V9/runs/sft_queue.log"
NEED_FREE="${NEED_FREE:-18500}"
MAX_UTIL="${MAX_UTIL:-15}"
POLL="${POLL:-60}"
DEADLINE_H="${DEADLINE_H:-72}"

TEMPLATES=(
  "$V9/sft_mix_v2_continue79_job.json"
  "$V9/sft_mix_v2_final_job.json"
)

mkdir -p "$V9/runs"
log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" >>"$LOG"
}

if [[ ! -s "$TOKEN_FILE" ]]; then
  log "missing token file $TOKEN_FILE"
  exit 2
fi
token="$(cat "$TOKEN_FILE")"

pick_gpu() {
python3 - "$NEED_FREE" "$MAX_UTIL" <<'PY'
import subprocess, sys
need, max_util = int(sys.argv[1]), int(sys.argv[2])
rows = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
     "--format=csv,noheader,nounits"], text=True).strip().splitlines()
best = None
for row in rows:
    idx, free, util = [int(x.strip()) for x in row.split(",")]
    if free >= need and util <= max_util:
        if best is None or free > best[1]:
            best = (idx, free)
if best:
    print(best[0], best[1])
PY
}

job_status() {
python3 - "$BASE" "$token" "$1" <<'PY'
import json, sys, urllib.request
base, token, job = sys.argv[1:4]
req = urllib.request.Request(
    f"{base}/api/jobs/{job}", headers={"Authorization": "Bearer " + token}
)
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        print(json.load(r).get("status", "unknown"))
except Exception:
    print("unknown")
PY
}

submit_job() {
  local template="$1" gpu="$2" tmp out
  tmp="$(mktemp)"
  sed "s/__GPUS__/${gpu}/" "$template" >"$tmp"
  out="$(python3 "$SUBMIT" "$BASE" "$token" "$tmp" 2>&1)"
  rm -f "$tmp"
  printf '%s\n' "$out" | sed -n 's/^JOB_ID=//p'
}

start=$(date +%s)
deadline=$((DEADLINE_H * 3600))
log "queue start: ${#TEMPLATES[@]} runs, need_free=${NEED_FREE}MiB max_util=${MAX_UTIL}% poll=${POLL}s"

for template in "${TEMPLATES[@]}"; do
  name="$(basename "$template" .json)"
  job_id=""
  while [[ -z "$job_id" ]]; do
    read -r gpu free < <(pick_gpu)
    if [[ -n "${gpu:-}" ]]; then
      job_id="$(submit_job "$template" "$gpu")"
      if [[ -n "$job_id" ]]; then
        log "$name: submitted $job_id on gpu${gpu} (free ${free}MiB)"
        break
      fi
      log "$name: submit failed on gpu${gpu}, will retry"
    else
      log "$name: waiting for idle gpu"
    fi
    if (( $(date +%s) - start > deadline )); then
      log "$name: deadline reached, aborting queue"
      exit 1
    fi
    sleep "$POLL"
  done

  while true; do
    status="$(job_status "$job_id")"
    case "$status" in
      succeeded|failed|stopped)
        log "$name: $job_id finished with $status"
        break
        ;;
    esac
    if (( $(date +%s) - start > deadline )); then
      log "$name: deadline reached while $job_id still running"
      exit 1
    fi
    sleep "$POLL"
  done
done

log "queue done"
