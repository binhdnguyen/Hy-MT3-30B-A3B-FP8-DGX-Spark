# Hy-MT3 bench zhvi-nvfp4-draft-k4 / real / 20261201-182535

`{"IMAGE": "vllm/vllm-openai:v0.34.0-aarch64", "VARIANT": "fp8", "MAX_NUM_SEQS": "64", "MAX_MODEL_LEN": "8192", "KV_CACHE_DTYPE": "fp8", "GPU_UTIL": "0.45", "MOE_BACKEND": "auto", "MAX_NUM_BATCHED_TOKENS": "16384", "SPEC_METHOD": "draft", "SPEC_TOKENS": "3"}`

| c | sum out tok/s | prompt tok/s | req/s | per-stream tok/s p50 | TTFT p50 ms | TTFT p95 ms | errors |
|---|---|---|---|---|---|---|---|
| 32 | 390.7 | 42.2 | 0.00 | nan | nan | nan | 0 |
| 64 | 408.7 | 12.7 | 0.00 | nan | nan | nan | 0 |
