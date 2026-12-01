# Hy-MT3 bench nvfp4-k4-blk / real / 20261130-224059

`{"IMAGE": "vllm/vllm-openai:v0.34.0-aarch64", "VARIANT": "nvfp4", "MAX_NUM_SEQS": "64", "MAX_MODEL_LEN": "8192", "KV_CACHE_DTYPE": "fp8", "GPU_UTIL": "0.45", "MOE_BACKEND": "auto", "MAX_NUM_BATCHED_TOKENS": "16384", "SPEC_METHOD": "draft", "SPEC_TOKENS": "4"}`

| c | sum out tok/s | prompt tok/s | req/s | per-stream tok/s p50 | TTFT p50 ms | TTFT p95 ms | errors |
|---|---|---|---|---|---|---|---|
| 32 | 689.6 | 854.6 | 8.80 | 24.9 | 467 | 621 | 0 |
| 64 | 1105.3 | 1369.9 | 13.73 | 20.0 | 579 | 773 | 0 |
