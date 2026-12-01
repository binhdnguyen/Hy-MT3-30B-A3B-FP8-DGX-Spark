#!/usr/bin/env bash
# Train the Hy-MT3 MTP drafter with AngelSpec (online, colocated on this one GB10).
#   DATA=~/ai/hy-mt3/mtp/data/train.angelspec.jsonl mtp/train.sh [config overrides...]
#   e.g. mtp/train.sh training.num_train_steps=20 output_dir=/work/outputs/smoke
# Needs the GPU to itself: stop the Hy-MT3 server first (./stop.sh).
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="${MODELS:-$HOME/ai/hy-mt3/models}"
DATA="${DATA:-$HOME/ai/hy-mt3/mtp/data/train.angelspec.jsonl}"
IMAGE="${IMAGE:-angelspec-hymt3:9f11dd0}"
CONFIG="${CONFIG:-/work/configs/hymt3_mtp_colocate.yaml}"
NAME="${NAME:-hymt3-mtp-train}"
[[ -f "$DATA" ]] || { echo "missing $DATA" >&2; exit 1; }
if docker ps -a --format '{{.Names}}' | grep -qE '^(hymt3-vllm|hymt3-gen)$'; then
  echo "a Hy-MT3 server container is up: stop it first (./stop.sh)" >&2; exit 1
fi
mkdir -p "$R/mtp/outputs" "$R/mtp/cache" "$R/mtp/logs"
LOG="$R/mtp/logs/train-$(date +%Y%m%d-%H%M%S).log"
echo "log: $LOG"
docker run --rm --name "$NAME" --gpus all --ipc host --network host --shm-size 32g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e ANGELSPEC_LOG_LEVEL=INFO -e TORCHINDUCTOR_CACHE_DIR=/work/cache/inductor \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e ANGELSPEC_MTP_INIT_PATH=/models/Hy-MT3-30B-A3B-bf16-partial \
  -e ANGELSPEC_SANITY_STEPS="${ANGELSPEC_SANITY_STEPS:-0}" \
  -v "$R/mtp:/work" -v "$MODELS:/models:ro" -v "$(dirname "$DATA"):/data:ro" \
  "$IMAGE" python3 -m angelspec.train_entry --config "$CONFIG" \
    dataset.train_data_path="/data/$(basename "$DATA")" "$@" 2>&1 | tee "$LOG"
# Outputs are written by root inside the container: hand them back to the invoking user.
docker run --rm -v "$R/mtp:/work" --entrypoint chown "$IMAGE" -R "$(id -u):$(id -g)" /work/outputs /work/cache /work/logs || true
