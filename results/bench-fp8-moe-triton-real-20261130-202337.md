# Hy-MT3 bench fp8-moe-triton / real / 20261130-202337

`{"IMAGE": "vllm/vllm-openai:v0.34.0-aarch64", "VARIANT": "fp8", "MAX_NUM_SEQS": "32", "MAX_MODEL_LEN": "8192", "KV_CACHE_DTYPE": "fp8", "GPU_UTIL": "0.45", "MOE_BACKEND": "triton", "MAX_NUM_BATCHED_TOKENS": "16384"}`

| c | sum out tok/s | prompt tok/s | req/s | per-stream tok/s p50 | TTFT p50 ms | TTFT p95 ms | errors |
|---|---|---|---|---|---|---|---|
| 1 | 49.0 | 63.0 | 0.77 | 53.0 | 118 | 155 | 0 |
| 16 | 193.7 | 237.8 | 2.20 | 12.4 | 271 | 356 | 0 |
| 32 | 301.2 | 387.7 | 3.55 | 9.7 | 336 | 394 | 0 |
