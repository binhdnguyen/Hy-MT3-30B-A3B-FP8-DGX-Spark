# Hy-MT3 bench fp8 / synthetic / 20261130-201814

`{"IMAGE": "vllm/vllm-openai:v0.34.0-aarch64", "VARIANT": "fp8", "MAX_NUM_SEQS": "32", "MAX_MODEL_LEN": "8192", "KV_CACHE_DTYPE": "fp8", "GPU_UTIL": "0.45", "MOE_BACKEND": "auto", "MAX_NUM_BATCHED_TOKENS": "16384"}`

| c | sum out tok/s | prompt tok/s | req/s | per-stream tok/s p50 | TTFT p50 ms | TTFT p95 ms | errors |
|---|---|---|---|---|---|---|---|
| 1 | 51.0 | 10.6 | 0.10 | 51.4 | 99 | 103 | 0 |
| 8 | 149.1 | 11.3 | 0.00 | nan | nan | nan | 0 |
| 16 | 215.1 | 42.5 | 0.00 | nan | nan | nan | 0 |
| 32 | 335.8 | 76.6 | 0.00 | nan | nan | nan | 0 |
