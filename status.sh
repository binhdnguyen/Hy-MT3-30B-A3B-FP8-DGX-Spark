#!/usr/bin/env bash
# One-screen status: container, health, live load from /metrics, memory.
source "$(dirname "$0")/lib.sh"

docker ps -a --filter "name=^/${CONTAINER}$" --format 'container: {{.Names}}  {{.Status}}  {{.Image}}  variant={{.Label "variant"}}'
if curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "health: ok  (http://127.0.0.1:$PORT/v1)"
  curl -fsS -m 5 "http://127.0.0.1:$PORT/metrics" | python3 -c '
import re, sys
want = {"vllm:num_requests_running": "running", "vllm:num_requests_waiting": "waiting",
        "vllm:kv_cache_usage_perc": "kv_cache_usage", "vllm:prefix_cache_hits_total": "prefix_hits_tokens",
        "vllm:generation_tokens_total": "generated_tokens_total", "vllm:num_preemptions_total": "preemptions"}
vals = {}
for line in sys.stdin:
    if line.startswith("#"): continue
    m = re.match(r"([a-zA-Z_:]+)(\{[^}]*\})?\s+([0-9.eE+-]+)", line)
    if m and m.group(1) in want:
        vals[want[m.group(1)]] = vals.get(want[m.group(1)], 0) + float(m.group(3))
for k, v in vals.items():
    print(f"  {k}: {v:.3f}" if k == "kv_cache_usage" else f"  {k}: {v:.0f}")'
else
  echo "health: DOWN on :$PORT"
fi
echo "MemAvailable: $(mem_avail_gib) GiB"
