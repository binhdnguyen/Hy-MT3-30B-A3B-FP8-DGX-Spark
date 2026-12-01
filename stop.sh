#!/usr/bin/env bash
# Stop the Hy-MT3 container and confirm unified memory was given back.
source "$(dirname "$0")/lib.sh"

before="$(mem_avail_gib)"
if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  log "stopping $CONTAINER"
  docker stop -t 30 "$CONTAINER" >/dev/null || true
  docker rm -f "$CONTAINER" >/dev/null || true
else
  log "$CONTAINER is not running"
fi
pkill -f "docker logs -f $CONTAINER" 2>/dev/null || true

for _ in $(seq 1 20); do
  now="$(mem_avail_gib)"
  (( now > before + 20 )) && break
  sleep 1
done
log "MemAvailable ${before} -> $(mem_avail_gib) GiB"
