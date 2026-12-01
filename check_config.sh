#!/usr/bin/env bash
# Validate every vLLM flag against the real checkpoint without loading the model.
# Safe while other model servers hold the GPU.   VARIANT=nvfp4 SPEC_METHOD=draft ./check_config.sh
source "$(dirname "$0")/lib.sh"
require_weights
ARGS="$(vllm_args)"
DRAFT_MOUNT=""
[[ "$SPEC_METHOD" == draft ]] && DRAFT_MOUNT="-v $(printf %q "$MODELS_ROOT/$DRAFT_DIR"):/draft:ro"
eval "docker run --rm --gpus all -v $(printf %q "$(variant_dir)"):/model:ro $DRAFT_MOUNT \
  -v $(printf %q "$RECIPE_DIR/tools/check_config.py"):/c.py:ro -e HF_HUB_OFFLINE=1 \
  --entrypoint python3 $IMAGE /c.py $ARGS" 2>&1 | grep -vE '^W[0-9]{4} |deprecated'
