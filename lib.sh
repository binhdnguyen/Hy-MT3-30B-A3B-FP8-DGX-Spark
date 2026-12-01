#!/usr/bin/env bash
# Shared helpers for the Hy-MT3 vLLM recipe. Sourced by start/stop/status/etc.
set -euo pipefail

RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Environment overrides win over local.env, which wins over config.env.
_load_env() {
  local __k
  local -A __env=()
  for __k in $(grep -hoE '^[A-Z_][A-Z0-9_]*=' "$RECIPE_DIR/config.env" "$RECIPE_DIR/local.env" 2>/dev/null | tr -d =); do
    [[ -v $__k ]] && __env[$__k]="${!__k}"
  done
  set -a
  # shellcheck disable=SC1091
  . "$RECIPE_DIR/config.env"
  # shellcheck disable=SC1091
  [[ -f "$RECIPE_DIR/local.env" ]] && . "$RECIPE_DIR/local.env"
  set +a
  for __k in "${!__env[@]}"; do
    printf -v "$__k" '%s' "${__env[$__k]}"
    export "${__k?}"
  done
}
_load_env

log()  { printf '\033[1;36m[hymt3]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[hymt3] WARN:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[hymt3] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

variant_repo() { case "$VARIANT" in fp8) echo "$FP8_REPO";; nvfp4) echo "$NVFP4_REPO";; *) die "VARIANT must be fp8 or nvfp4 (got $VARIANT)";; esac; }
variant_rev()  { case "$VARIANT" in fp8) echo "$FP8_REVISION";; nvfp4) echo "$NVFP4_REVISION";; esac; }
variant_dir()  { case "$VARIANT" in fp8) echo "$MODELS_ROOT/$FP8_DIR";; nvfp4) echo "$MODELS_ROOT/$NVFP4_DIR";; esac; }

kv_dtype()     { if [[ "$VARIANT" == nvfp4 ]]; then echo "$NVFP4_KV_CACHE_DTYPE"; else echo "$KV_CACHE_DTYPE"; fi; }

mem_avail_gib() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }

# Weights must be complete before start: no lazy download inside the container.
require_weights() {
  local d; d="$(variant_dir)"
  [[ -f "$d/config.json" && -f "$d/model.safetensors.index.json" ]] \
    || die "weights missing in $d — run ./download.sh${VARIANT:+ $VARIANT}"
  if compgen -G "$d/.cache/huggingface/download/*.incomplete" >/dev/null; then
    die "download not finished in $d (.incomplete files present) — rerun ./download.sh $VARIANT"
  fi
  python3 - "$d" <<'PY' || die "shards listed in the index are missing in $d"
import json, os, sys
d = sys.argv[1]
need = set(json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"].values())
miss = [f for f in sorted(need) if not os.path.isfile(os.path.join(d, f))]
if miss:
    print("missing:", *miss, file=sys.stderr); sys.exit(1)
PY
}

require_port_free() {
  if ss -ltnH "sport = :$PORT" 2>/dev/null | grep -q .; then
    die "port $PORT is already in use:
$(ss -ltnpH "sport = :$PORT" 2>/dev/null)"
  fi
}

require_no_stale_container() {
  if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    die "container $CONTAINER already exists ($(docker ps -a --filter name=^/${CONTAINER}$ --format '{{.Status}}')). Run ./stop.sh first."
  fi
}

# GB10 has 121 GiB unified memory: other model servers must be stopped first.
require_memory() {
  local avail; avail="$(mem_avail_gib)"
  if (( avail < MIN_AVAIL_GIB )); then
    warn "MemAvailable ${avail} GiB < MIN_AVAIL_GIB ${MIN_AVAIL_GIB} GiB. Likely holders:"
    docker ps --format '  container {{.Names}} ({{.Image}}) {{.Status}}' >&2 || true
    pgrep -af 'comfy|ComfyUI|llama-server|vllm|tensorfold' 2>/dev/null | grep -v -e "$RECIPE_DIR" -e 'Hy-MT3' -e docker-init \
      | sed 's/^/  proc /' | cut -c1-160 >&2 || true
    die "free memory first: stop the other model servers listed above (vLLM, llama.cpp, ComfyUI, ...), or lower GPU_UTIL/MIN_AVAIL_GIB knowingly."
  fi
  log "MemAvailable ${avail} GiB (>= ${MIN_AVAIL_GIB}) ok"
}

# KV budget printout: 48 layers x 4 KV heads x 128 dim x 2 (K,V) x bytes/elem.
print_kv_math() {
  python3 - "$(kv_dtype)" "$MAX_NUM_SEQS" "$MAX_MODEL_LEN" "$GPU_UTIL" <<'PY'
import sys
dt, seqs, ctx, util = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
b = 1 if dt.startswith("fp8") else 2
per_tok = 48 * 4 * 128 * 2 * b
need = per_tok * seqs * ctx / 2**30
print(f"[hymt3] KV {dt}: {per_tok//1024} KiB/token; worst case {seqs} x {ctx} = {need:.1f} GiB;"
      f" budget {util*121:.0f} GiB total incl. weights")
PY
}

vllm_args() {
  local args=(
    /model
    --served-model-name "$SERVED_NAME" "$SERVED_ALIAS"
    --host "$HOST" --port "$PORT"
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
    --gpu-memory-utilization "$GPU_UTIL"
    --kv-cache-dtype "$(kv_dtype)"
    --enable-prefix-caching
    --enable-chunked-prefill
    --reasoning-parser hy_v3
    --async-scheduling
    --performance-mode "$PERF_MODE"
    --optimization-level "$OPT_LEVEL"
    --generation-config vllm
    --override-generation-config "{\"temperature\":$TEMPERATURE,\"top_p\":$TOP_P,\"top_k\":$TOP_K,\"repetition_penalty\":$REPETITION_PENALTY,\"max_new_tokens\":$MAX_TOKENS}"
  )
  [[ "$MOE_BACKEND" != "auto" ]] && args+=(--moe-backend "$MOE_BACKEND")
  [[ -n "${ATTN_BACKEND:-}" ]] && args+=(--attention-backend "$ATTN_BACKEND")
  case "$SPEC_METHOD" in
    none|"") ;;
    ngram) args+=(--speculative-config "{\"method\":\"ngram\",\"num_speculative_tokens\":$SPEC_TOKENS,\"prompt_lookup_min\":$NGRAM_MIN,\"prompt_lookup_max\":$NGRAM_MAX}") ;;
    mtp) args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$SPEC_TOKENS}") ;;
    draft) args+=(--speculative-config "{\"method\":\"draft_model\",\"model\":\"/draft\",\"num_speculative_tokens\":$SPEC_TOKENS,\"draft_sample_method\":\"$SPEC_DRAFT_SAMPLE\",\"rejection_sample_method\":\"$SPEC_REJECTION\"}") ;;
    *) die "SPEC_METHOD must be none, ngram, draft or mtp (got $SPEC_METHOD)" ;;
  esac
  # shellcheck disable=SC2206
  [[ -n "${EXTRA_ARGS:-}" ]] && args+=($EXTRA_ARGS)
  printf '%q ' "${args[@]}"
}

wait_healthy() {
  local t0=$SECONDS
  log "waiting for http://127.0.0.1:$PORT/health (timeout ${HEALTH_TIMEOUT_S}s)"
  until curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
      docker logs --tail 60 "$CONTAINER" 2>&1 || true
      die "container $CONTAINER exited during startup (log tail above, full log: ./logs.sh)"
    fi
    (( SECONDS - t0 > HEALTH_TIMEOUT_S )) && die "not healthy after ${HEALTH_TIMEOUT_S}s (./logs.sh)"
    sleep 5
  done
  log "healthy after $((SECONDS - t0))s"
}
