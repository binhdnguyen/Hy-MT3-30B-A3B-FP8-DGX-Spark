#!/usr/bin/env bash
# Follow the server log (Ctrl-C to quit). ./logs.sh 200 = last 200 lines only.
source "$(dirname "$0")/lib.sh"
if [[ -n "${1:-}" ]]; then docker logs --tail "$1" "$CONTAINER" 2>&1; else docker logs -f --tail 100 "$CONTAINER" 2>&1; fi
