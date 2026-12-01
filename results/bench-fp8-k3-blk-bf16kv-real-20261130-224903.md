# Hy-MT3 bench fp8-k3-blk-bf16kv / real / 20261130-224903

`{"IMAGE": "vllm/vllm-openai:v0.34.0-aarch64", "VARIANT": "fp8", "MAX_NUM_SEQS": "64", "MAX_MODEL_LEN": "8192", "KV_CACHE_DTYPE": "auto", "GPU_UTIL": "0.45", "MOE_BACKEND": "auto", "MAX_NUM_BATCHED_TOKENS": "16384", "SPEC_METHOD": "draft", "SPEC_TOKENS": "3"}`

| c | sum out tok/s | prompt tok/s | req/s | per-stream tok/s p50 | TTFT p50 ms | TTFT p95 ms | errors |
|---|---|---|---|---|---|---|---|
| 32 | 488.2 | 593.2 | 5.93 | 17.4 | 575 | 751 | 0 |
| 64 | 818.6 | 1014.7 | 10.03 | 14.5 | 678 | 897 | 0 |
