#!/usr/bin/env bash
# Find the fastest working config on THIS Spark: restarts the server once per
# candidate and runs a short 32-way bench on each. Takes ~3-5 min per candidate.
#   ./sweep.sh                         # MoE backends for fp8
#   ./sweep.sh variants                # fp8 vs nvfp4 (auto backend)
#   CANDIDATES="auto triton" ./sweep.sh
#   SWEEP_C="16 32 48" ./sweep.sh      # concurrency levels per candidate
source "$(dirname "$0")/lib.sh"

MODE="${1:-moe}"
SWEEP_C="${SWEEP_C:-32}"
DUR="${SWEEP_DURATION:-45}"
OUT="$RECIPE_DIR/results/sweep-$MODE-$(date +%Y%m%d-%H%M%S).md"
mkdir -p "$RECIPE_DIR/results"

case "$MODE" in
  moe)      CANDIDATES="${CANDIDATES:-auto cutlass flashinfer_cutlass triton marlin}" ;;
  variants) CANDIDATES="${CANDIDATES:-fp8 nvfp4}" ;;
  *) die "usage: $0 [moe|variants]" ;;
esac

echo "# sweep $MODE ($(date -Iseconds)), c=$SWEEP_C, window ${DUR}s" >"$OUT"
for cand in $CANDIDATES; do
  log "=== candidate: $cand"
  "$RECIPE_DIR/stop.sh" >/dev/null 2>&1 || true
  if [[ "$MODE" == moe ]]; then export MOE_BACKEND="$cand"; tag="$VARIANT-moe-$cand"
  else export VARIANT="$cand" MOE_BACKEND=auto; tag="$cand"; fi
  if ! "$RECIPE_DIR/start.sh"; then
    warn "$cand failed to start"
    { echo; echo "## $tag: FAILED TO START"; echo '```'; docker logs --tail 25 "$CONTAINER" 2>&1 | cut -c1-300; echo '```'; } >>"$OUT"
    continue
  fi
  picked="$(docker logs "$CONTAINER" 2>&1 | grep -ioE "using [a-z0-9_ ]*moe backend" | head -1 || true)"
  ( cd "$RECIPE_DIR" && python3 smoke_test.py >/dev/null 2>&1 ) && smoke=pass || smoke=FAIL
  # shellcheck disable=SC2086
  ( cd "$RECIPE_DIR" && python3 bench.py -c $SWEEP_C -d "$DUR" -w 15 --tag "$tag" ) | tee /tmp/hymt3-sweep-last.txt
  { echo; echo "## $tag  (smoke: $smoke) ${picked:+— log: $picked}"; echo '```'; cat /tmp/hymt3-sweep-last.txt; echo '```'; } >>"$OUT"
done
"$RECIPE_DIR/stop.sh" >/dev/null 2>&1 || true
log "summary written to ${OUT#$RECIPE_DIR/}"
cat "$OUT"
