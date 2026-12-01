# Hy-MT3 bench fp8-mtp-k3-hymt3-mtp-full-kl / real / 20261201-154301

`{"IMAGE": "vllm/vllm-openai:v0.34.0-aarch64", "VARIANT": "fp8", "MAX_NUM_SEQS": "64", "MAX_MODEL_LEN": "8192", "KV_CACHE_DTYPE": "fp8", "GPU_UTIL": "0.45", "MOE_BACKEND": "auto", "MAX_NUM_BATCHED_TOKENS": "16384", "SPEC_METHOD": "mtp", "SPEC_TOKENS": "3"}`

| c | sum out tok/s | prompt tok/s | req/s | per-stream tok/s p50 | TTFT p50 ms | TTFT p95 ms | errors |
|---|---|---|---|---|---|---|---|
| 32 | 309.6 | 375.5 | 3.47 | 8.4 | 462 | 549 | 0 |
| 64 | 526.5 | 644.2 | 5.93 | 7.3 | 535 | 622 | 0 |
