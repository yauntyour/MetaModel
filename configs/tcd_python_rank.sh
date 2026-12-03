#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: tcd_python_rank.sh <script> [args...]" >&2
    exit 2
fi

script="$1"
shift
rank="${RANK:-0}"
IFS=',' read -r -a gpu_list <<< "${CUDA_VISIBLE_DEVICES:-0}"
gpu="${gpu_list[$rank]}"

case "$script" in
    /*) container_script="$script" ;;
    *) container_script="/app/v9/$script" ;;
esac

v9_root="/home/kxqandccx/yauntyours/MetaModel/v9"
job_dir="${TC_JOB_DIR:-/home/kxqandccx/yauntyours/MetaModel/tcdata/jobs/manual}"
host_stop="${TC_STOP_FILE:-}"
container_stop="$host_stop"
if [[ -n "$host_stop" && "$host_stop" == "$v9_root"* ]]; then
    container_stop="/app/v9${host_stop#$v9_root}"
fi

exec sudo -n docker run --rm \
    --name "v9-tcd-${TC_JOB_ID:-manual}-r${rank}" \
    --gpus all \
    --network host \
    -e CUDA_VISIBLE_DEVICES="$gpu" \
    -e RANK="$rank" \
    -e WORLD_SIZE="${WORLD_SIZE:-1}" \
    -e LOCAL_RANK=0 \
    -e MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" \
    -e MASTER_PORT="${MASTER_PORT:-29500}" \
    -e TC_JOB_ID="${TC_JOB_ID:-manual}" \
    -e TC_JOB_DIR="$job_dir" \
    -e TC_RANK="$rank" \
    -e TC_SERVER="${TC_SERVER:-}" \
    -e TC_TOKEN="${TC_TOKEN:-}" \
    -e TC_STOP_FILE="$container_stop" \
    -e PYTHONPATH="/app/v9/sdk" \
    -e PYTHONUNBUFFERED=1 \
    -e MM_TCD_METRICS=1 \
    -e OMP_NUM_THREADS=4 \
    --shm-size=8g \
    -w /app/v9 \
    -v "$v9_root:/app/v9" \
    -v "$job_dir:$job_dir" \
    --entrypoint /usr/bin/python3 \
    metamodel-console:py-l20 \
    "$container_script" "$@"
