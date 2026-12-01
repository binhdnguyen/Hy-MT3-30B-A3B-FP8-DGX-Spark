# Hy-MT3 bench nvfp4-b16k / prefill / 20261130-211558

`{"IMAGE": "vllm/vllm-openai:v0.34.0-aarch64", "VARIANT": "fp8", "MAX_NUM_SEQS": "32", "MAX_MODEL_LEN": "8192", "KV_CACHE_DTYPE": "fp8", "GPU_UTIL": "0.45", "MOE_BACKEND": "auto", "MAX_NUM_BATCHED_TOKENS": "16384"}`

| c | sum out tok/s | prompt tok/s | req/s | per-stream tok/s p50 | TTFT p50 ms | TTFT p95 ms | errors |
|---|---|---|---|---|---|---|---|
| 1 | 3.8 | 7718.4 | 3.93 | nan | 262 | 272 | 0 |
| 4 | 4.5 | 9209.0 | 4.76 | nan | 879 | 890 | 0 |
| 16 | 4.8 | 9750.3 | 4.56 | nan | 3329 | 3382 | 0 |
