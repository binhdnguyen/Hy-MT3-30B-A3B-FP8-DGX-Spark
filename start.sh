#!/usr/bin/env bash
# Start Hy-MT3 on this Spark. DRY_RUN=1 prints the docker command only.
#   ./start.sh                 # fp8, 32 seqs, :8890
#   VARIANT=nvfp4 ./start.sh   # community NVFP4 build for A/B
source "$(dirname "$0")/lib.sh"

MODEL_DIR="$(variant_dir)"
ARGS="$(vllm_args)"
DRAFT_MOUNT=()
if [[ "$SPEC_METHOD" == draft ]]; then
  [[ -f "$MODELS_ROOT/$DRAFT_DIR/config.json" ]] || die "draft model missing: $MODELS_ROOT/$DRAFT_DIR (run ./download.sh draft)"
  DRAFT_MOUNT=(-v "$MODELS_ROOT/$DRAFT_DIR:/draft:ro")
fi

CMD=(docker run -d --name "$CONTAINER"
  --gpus all --ipc host --network host --shm-size 16g
  --ulimit memlock=-1 --ulimit stack=67108864
  --restart no ${CPUSET:+--cpuset-cpus "$CPUSET"}
  --label "recipe=hy-mt3" --label "variant=$VARIANT"
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -e VLLM_TUNED_CONFIG_FOLDER=/moe-configs
  -v "$MODEL_DIR:/model:ro" "${DRAFT_MOUNT[@]}"
  -v "$RECIPE_DIR/moe-configs:/moe-configs:ro"
  -v "$RECIPE_DIR/cache/vllm:/root/.cache/vllm"
  --entrypoint vllm
  "$IMAGE" serve)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${CMD[@]}"; echo "$ARGS"; exit 0
fi

log "variant=$VARIANT repo=$(variant_repo) dir=$MODEL_DIR image=$IMAGE spec=$SPEC_METHOD${SPEC_METHOD:+/$SPEC_TOKENS}"
require_weights
require_no_stale_container
require_port_free
require_memory
print_kv_math
mkdir -p "$RECIPE_DIR/moe-configs" "$RECIPE_DIR/cache/vllm" "$RECIPE_DIR/logs"

eval "$(printf '%q ' "${CMD[@]}") $ARGS" >/dev/null
LOGFILE="$RECIPE_DIR/logs/server-$VARIANT-$(date +%Y%m%d-%H%M%S).log"
log "container $CONTAINER started; streaming log to ${LOGFILE#$RECIPE_DIR/}"
nohup docker logs -f "$CONTAINER" >"$LOGFILE" 2>&1 </dev/null &
disown || true

wait_healthy
curl -fsS "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; [print("[hymt3] serving", m["id"], "max_model_len", m.get("max_model_len")) for m in json.load(sys.stdin)["data"]]'
docker logs "$CONTAINER" 2>&1 | grep -iE "moe backend|Using .*MoE|attention backend|kv cache|default MoE config|Maximum concurrency|GPU KV cache size" | tail -8 | sed 's/^/[hymt3] log: /' || true
log "ready: http://$(hostname -I | awk '{print $1}'):$PORT/v1  (model: $SERVED_NAME)"
log "next: python3 smoke_test.py && python3 bench.py"
