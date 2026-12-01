# Hy-MT3 bench fp8-moe-marlin / real / 20261130-202910

`{"IMAGE": "vllm/vllm-openai:v0.34.0-aarch64", "VARIANT": "fp8", "MAX_NUM_SEQS": "32", "MAX_MODEL_LEN": "8192", "KV_CACHE_DTYPE": "fp8", "GPU_UTIL": "0.45", "MOE_BACKEND": "marlin", "MAX_NUM_BATCHED_TOKENS": "16384"}`

| c | sum out tok/s | prompt tok/s | req/s | per-stream tok/s p50 | TTFT p50 ms | TTFT p95 ms | errors |
|---|---|---|---|---|---|---|---|
| 1 | 49.3 | 64.1 | 0.75 | 53.2 | 114 | 149 | 0 |
| 16 | 194.8 | 235.9 | 2.32 | 12.4 | 267 | 313 | 0 |
| 32 | 303.4 | 394.3 | 3.60 | 9.8 | 327 | 389 | 0 |
