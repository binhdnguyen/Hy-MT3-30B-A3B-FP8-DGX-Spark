#!/usr/bin/env bash
# Tune the Triton fused-MoE kernel for Hy-MT3's exact shape on this GB10.
# vLLM 0.34 ships no tuned config for E=128,N=768,device_name=NVIDIA_GB10,
# dtype=fp8_w8a8, so the Triton path runs on generic defaults.
# Only matters when the server runs MOE_BACKEND=triton (see ./sweep.sh).
# Needs the GPU free (stop other model servers), takes ~20-60 min.
#   ./tune_moe.sh
#   BATCHES="1 8 16 32 64 128 256 512 1024 2048 4096 8192" ./tune_moe.sh
source "$(dirname "$0")/lib.sh"

BATCHES="${BATCHES:-1 2 4 8 16 24 32 48 64 96 128 256 512 1024 2048 4096 8192 16384}"
require_no_stale_container
(( $(mem_avail_gib) >= 20 )) || die "need >= 20 GiB MemAvailable for tuning"

# benchmark_moe.py does not know HYV3ForCausalLM. HYV3 experts have exactly
# the Qwen3-MoE layout (E experts, top-k, moe_intermediate_size, hidden_size),
# so tune against a shape-identical Qwen3-MoE shim config.
SHIM="$RECIPE_DIR/cache/moe-shim"
mkdir -p "$SHIM" "$RECIPE_DIR/moe-configs"
python3 - "$(variant_dir)/config.json" "$SHIM/config.json" <<'PY'
import json, sys
src = json.load(open(sys.argv[1]))
json.dump({
    "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
    "num_experts": src["num_experts"], "num_experts_per_tok": src["num_experts_per_tok"],
    "moe_intermediate_size": src["moe_intermediate_size"], "hidden_size": src["hidden_size"],
    "intermediate_size": src["intermediate_size"], "num_hidden_layers": src["num_hidden_layers"],
    "num_attention_heads": src["num_attention_heads"], "num_key_value_heads": src["num_key_value_heads"],
    "vocab_size": src["vocab_size"], "torch_dtype": "bfloat16",
}, open(sys.argv[2], "w"), indent=2)
print(f"[hymt3] shim: E={src['num_experts']} topk={src['num_experts_per_tok']} "
      f"N={src['moe_intermediate_size']} K={src['hidden_size']}")
PY

# shellcheck disable=SC2086
docker run --rm --gpus all --ipc host --shm-size 8g \
  -v "$SHIM:/shim:ro" -v "$RECIPE_DIR/moe-configs:/out" \
  --entrypoint python3 "$IMAGE" \
  /vllm-workspace/benchmarks/kernels/benchmark_moe.py \
  --model /shim --dtype fp8_w8a8 --tune --save-dir /out --batch-size $BATCHES \
  2>&1 | tee "$RECIPE_DIR/logs/tune-moe-$(date +%Y%m%d-%H%M%S).log"

ls -la "$RECIPE_DIR/moe-configs"
log "start.sh mounts moe-configs/ as VLLM_TUNED_CONFIG_FOLDER; restart with MOE_BACKEND=triton to use it"
