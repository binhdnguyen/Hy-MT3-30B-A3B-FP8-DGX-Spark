#!/usr/bin/env bash
# AngelSpec can hang at shutdown after the final checkpoint ("Still waiting for pool
# capacity"). Once the final checkpoint is saved, give the run 3 min, then stop it so
# mtp/pipeline.sh can go on to convert / serve / bench.   mtp/watchdog.sh <name> <log>
NAME="$1"; LOG="$2"
until grep -q "Saving final checkpoint" "$LOG" 2>/dev/null; do
  docker ps --format "{{.Names}}" | grep -qx "$NAME" || { sleep 60; docker ps --format "{{.Names}}" | grep -qx "$NAME" || exit 0; }
  sleep 60
done
until [ "$(tr "\r" "\n" < "$LOG" | sed -n "/Saving final checkpoint/,\$p" | grep -c "Saved checkpoint")" -ge 1 ]; do sleep 20; done
echo "[watchdog $(date +%H:%M:%S)] final checkpoint saved; waiting 180 s for a clean exit"
sleep 180
if docker ps --format "{{.Names}}" | grep -qx "$NAME"; then
  echo "[watchdog $(date +%H:%M:%S)] $NAME still up: stopping it"; docker rm -f "$NAME"
fi
