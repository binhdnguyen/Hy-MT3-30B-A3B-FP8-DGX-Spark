#!/usr/bin/env bash
# Download weights (pinned revision) into $MODELS_ROOT, using the hf CLI that
# ships inside the vLLM image (nothing installed on the host). Resumable.
#   ./download.sh          # fp8 (default)
#   ./download.sh nvfp4    # community NVFP4 build for A/B
#   ./download.sh draft    # Hy-MT3-1.8B-FP8 + vocab padding -> speculative draft (default config)
#   ./download.sh all      # fp8 + draft + nvfp4
source "$(dirname "$0")/lib.sh"

dl() {
  local v="$1" repo rev dir
  VARIANT="$v"; repo="$(variant_repo)"; rev="$(variant_rev)"; dir="$(variant_dir)"
  mkdir -p "$dir"
  log "downloading $repo@$rev -> $dir"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$MODELS_ROOT:/models" --entrypoint hf "$IMAGE" \
    download "$repo" --revision "$rev" --local-dir "/models/$(basename "$dir")" --exclude 'imgs/*'
  VARIANT="$v" require_weights && log "$v complete: $(du -sh "$dir" | cut -f1)"
}

DRAFT_REPO=tencent/Hy-MT3-1.8B-FP8
DRAFT_REVISION=dbb191678ccb915dffcb1405d25429706ebe2895
draft() {
  local raw="$MODELS_ROOT/Hy-MT3-1.8B-FP8"
  mkdir -p "$raw"
  log "downloading $DRAFT_REPO@$DRAFT_REVISION -> $raw"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$MODELS_ROOT:/models" --entrypoint hf "$IMAGE" \
    download "$DRAFT_REPO" --revision "$DRAFT_REVISION" --local-dir /models/Hy-MT3-1.8B-FP8 --exclude 'imgs/*'
  log "padding vocab 120818 -> 120832 into $MODELS_ROOT/$DRAFT_DIR (same tokenizer; vLLM needs equal vocab_size)"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$MODELS_ROOT:/models" -v "$RECIPE_DIR/tools:/tools:ro" --entrypoint python3 "$IMAGE" \
    /tools/pad_draft_vocab.py /models/Hy-MT3-1.8B-FP8 "/models/$DRAFT_DIR" 120832
}

case "${1:-fp8}" in
  fp8|nvfp4) dl "$1" ;;
  draft) draft ;;
  all) dl fp8; draft; dl nvfp4 ;;
  *) die "usage: $0 [fp8|nvfp4|draft|all]" ;;
esac
