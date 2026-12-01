#!/usr/bin/env bash
# Unattended end-to-end MTP pipeline on one DGX Spark:
#   wait for generation -> merge data -> stop gen server -> train (colocated) ->
#   convert last checkpoint -> assemble served model -> serve FP8 + MTP k=3 ->
#   smoke test + 32/64-way bench -> results/mtp-<date>.md
# Run in tmux:  tmux new -d -s mtp-pipeline "mtp/pipeline.sh > mtp/logs/pipeline.log 2>&1"
set -uo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
M="${M:-$HOME/ai/hy-mt3/mtp/data}"
MODELS="${MODELS:-$HOME/ai/hy-mt3/models}"
RUN="${RUN:-hymt3-mtp-full}"
CONFIG="${CONFIG:-/work/configs/hymt3_mtp_full.yaml}"
SERVED="Hy-MT3-30B-A3B-FP8-MTP-$(date +%Y%m%d)"
IMAGE="${IMAGE:-angelspec-hymt3:9f11dd0}"
say() { echo "[pipeline $(date +%H:%M:%S)] $*"; }
cd "$R"

say "waiting for generation (GEN1_DONE in gen_part1.log, GEN2_DONE in gen_part2.log)"
until grep -q GEN1_DONE "$M/gen_part1.log" 2>/dev/null && grep -q GEN2_DONE "$M/gen_part2.log" 2>/dev/null; do sleep 60; done
cat "$M/prompts_train_part1.angelspec.jsonl" "$M/prompts_train_part2.angelspec.jsonl" > "$M/train.angelspec.jsonl"
cp "$M/prompts_eval.angelspec.jsonl" "$M/eval.angelspec.jsonl"
say "data: train $(wc -l < "$M/train.angelspec.jsonl"), eval $(wc -l < "$M/eval.angelspec.jsonl")"
tail -n 2 "$M/gen_part1.log" "$M/gen_part2.log" "$M/gen_eval.log" | sed 's/^/    /'

say "stopping the generation server"
./stop.sh

say "training ($CONFIG)"
DATA="$M/train.angelspec.jsonl" CONFIG="$CONFIG" NAME="$RUN" mtp/train.sh output_dir="/work/outputs/$RUN" \
  > "mtp/logs/$RUN.log" 2>&1
rc=$?
say "training exit $rc"
OUT="mtp/outputs/$RUN"
it=$(cat "$OUT/checkpoints/latest_checkpointed_iteration.txt" 2>/dev/null || true)
if [[ -z "$it" ]]; then say "no checkpoint: see mtp/logs/$RUN.log"; ./start.sh; exit 1; fi
CK="$OUT/checkpoints/iter_$(printf %07d "$it")"
say "converting $CK"
docker run --rm --gpus all -v "$R/mtp:/work" -v "$MODELS:/models:ro" "$IMAGE" \
  python3 tools/convert_mtp_to_hf.py --input-dir "/work/${CK#mtp/}" \
  --target-config /models/Hy-MT3-30B-A3B-FP8/config.json --output-dir "/work/outputs/$RUN/mtp_hf" -f
docker run --rm -v "$R/mtp:/work" --entrypoint chown "$IMAGE" -R "$(id -u):$(id -g)" /work/outputs
python3 mtp/make_served_model.py --target "$MODELS/Hy-MT3-30B-A3B-FP8" --mtp "$OUT/mtp_hf" --out "$MODELS/$SERVED" -f

say "serving $SERVED with MTP k=3"
export VARIANT=fp8 FP8_DIR="$SERVED" SPEC_METHOD=mtp SPEC_TOKENS=3 MAX_NUM_SEQS=64
if ! ./start.sh; then say "MTP serve failed; restoring the default server"; unset FP8_DIR SPEC_METHOD SPEC_TOKENS; ./start.sh; exit 1; fi
REPORT="results/mtp-$(date +%Y%m%d-%H%M).md"
{
  echo "# MTP drafter $RUN (checkpoint iter $it) — FP8 + MTP k=3, 64 seqs"
  echo; echo '```'; python3 smoke_test.py | tail -1; echo '```'
  echo; echo '```'; python3 bench.py -c 32 64 -d 60 -w 20 --tag "fp8-mtp-k3-$RUN" | grep -E "^ +[0-9]+ |c  sum"; echo '```'
  echo; echo '```'; curl -s localhost:8890/metrics | grep -E "^vllm:spec_decode_num_(accepted|draft|drafts)_tokens_total|^vllm:spec_decode_num_drafts_total" | sed 's/{[^}]*}//'; echo '```'
  echo; echo "Baselines (same box, 64 seqs): FP8 no draft 303/510, FP8 + 1.8B draft k3 521/895 tok/s @32/@64."
} > "$REPORT" 2>&1
say "report: $REPORT"; cat "$REPORT"
say "done (server left running with the MTP head)"
