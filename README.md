# Hy-MT3-30B-A3B-FP8 trên DGX Spark (GB10) bằng vLLM

> **English TL;DR.** Serve Tencent's 102-language translation model `tencent/Hy-MT3-30B-A3B-FP8` on **one NVIDIA DGX Spark** (GB10, 128 GB unified memory) with stock **vLLM 0.34**, tuned for many concurrent translation requests.
>
> - **Default: FP8 target + `Hy-MT3-1.8B-FP8` as the speculative draft (k=4).** The 1.8B shares the 30B tokenizer (all 120,000 base ids and merges identical), but vLLM requires an equal `vocab_size`, so `./download.sh draft` pads its embedding 120818 → 120832.
> - **Sum output tok/s at 32 concurrent requests:**
>
>   | Workload | No draft | 1.8B draft (k=4) | Gain |
>   |---|---|---|---|
>   | Mixed directions | 303 | **542** | +79% |
>   | Long zh→vi novel prompts | 328 | **519** | +58% |
>
>   At 64 concurrent with k=3: 895 (mixed) and 804 (zh→vi).
> - **NVFP4 (community) + draft:** 687 tok/s on short mixed prompts, but only 394 on long prompts, because it has no calibrated KV scales and runs a bf16 KV cache. Its output also differs from FP8 (chrF 87.7).
> - **Did not help:**
>   - the MoE kernel choice (decode is memory-bandwidth bound);
>   - prefill tuning (about 9.7k tok/s, under 10% of GPU time);
>   - n-gram speculation;
>   - a self-trained MTP head (AngelSpec; full pipeline in `mtp/`): +5% on zh→vi only and weak elsewhere.
> - **Quick start:** `docker pull vllm/vllm-openai:v0.34.0-aarch64 && ./download.sh fp8 && ./download.sh draft && ./start.sh && python3 smoke_test.py && python3 bench.py`
>
> The rest of this README is in Vietnamese.

Recipe chạy `tencent/Hy-MT3-30B-A3B-FP8` trên **một** Spark, tối ưu cho **32 request dịch đồng thời** và **tổng tok/s cao**. Có kèm smoke test, benchmark quét concurrency, script dò MoE backend, script tune kernel MoE cho GB10 và CLI dịch file song song.

- Model: `tencent/Hy-MT3-30B-A3B-FP8` @ `2f9b56b5`, kiến trúc `HYV3ForCausalLM` (MoE 30B / 3B active, 128 expert top-8 + 1 shared, 48 layer, GQA 32/4, head_dim 128), 102 ngôn ngữ, 30.6 GB.
- Engine: `vllm/vllm-openai:v0.34.0-aarch64` (vLLM 0.34.0, torch 2.14 + CUDA 13.0, FlashInfer 0.7.3).
- Endpoint: `http://<spark-ip>:8890/v1`, model id `hy-mt3-30b-a3b` (alias `hy-mt3`).
- Weights: `./download.sh fp8` (bản chính, `~/ai/hy-mt3/models/Hy-MT3-30B-A3B-FP8`), `./download.sh draft` (Hy-MT3-1.8B-FP8 đã pad vocab, dùng làm draft mặc định), `./download.sh nvfp4` (bản cộng đồng alpha-x-ai, chỉ để A/B).

## Chạy nhanh

GB10 chỉ có 121 GiB bộ nhớ dùng chung. `start.sh` **từ chối chạy** nếu còn dưới 60 GiB trống và liệt kê các model server khác đang giữ bộ nhớ; hãy dừng chúng trước.

```bash
git clone https://github.com/binhdnguyen/Hy-MT3-30B-A3B-FP8-DGX-Spark ~/ai/Hy-MT3-30B-A3B-FP8-DGX-Spark
cd ~/ai/Hy-MT3-30B-A3B-FP8-DGX-Spark
docker pull vllm/vllm-openai:v0.34.0-aarch64
./download.sh fp8 && ./download.sh draft      # ~32 GB
./start.sh                 # ~3-6 phút lần đầu (compile + CUDA graphs), lần sau nhanh hơn nhờ cache/
python3 smoke_test.py      # 7 bài kiểm tra chức năng
python3 bench.py           # quét c = 1 8 16 32, ~6 phút
./status.sh                # running / waiting / KV usage / bộ nhớ
./stop.sh                  # dừng và xác nhận bộ nhớ đã được trả lại
```

`DRY_RUN=1 ./start.sh` in ra lệnh `docker run` đầy đủ mà không chạy gì.

## Các file

| File | Việc |
|---|---|
| `config.env` | Mọi tham số mặc định. Muốn đổi thì ghi vào `local.env` (không bị ghi đè) hoặc truyền qua biến môi trường: `PORT=8891 ./start.sh`. Thứ tự ưu tiên: env > `local.env` > `config.env`. |
| `lib.sh` | Các guard chặn sớm (weights đủ shard, cổng trống, không có container cũ, đủ bộ nhớ), in phép tính KV, dựng tham số vLLM. |
| `start.sh` / `stop.sh` / `status.sh` / `logs.sh` | Vận hành. Log server được ghi vào `logs/server-<variant>-<time>.log`. |
| `check_config.sh` | Dựng engine config vLLM từ checkpoint thật **mà không nạp weights**: kiểm flag, quant, KV dtype, sampling. Chạy được ngay cả khi một model khác đang giữ GPU. |
| `download.sh [fp8\|nvfp4\|all]` | Tải weights theo revision đã pin, dùng `hf` có sẵn trong image (không cài gì lên host). Tải tiếp được nếu bị ngắt. |
| `smoke_test.py` | Kiểm tra mọi kiểu prompt trong model card: en→vi, zh→vi (prompt tiếng Trung), vi→en, thuật ngữ, văn phong, JSON giữ key và placeholder `{name}` `%d`, giữ đúng số dấu phân cách. Bắt thêm: rò `<think>`, ra sai ngôn ngữ (lẫn chữ CJK), `finish_reason != stop`. |
| `bench.py` | Quét concurrency với tải dịch thật (8 đoạn × 2-3 hướng dịch, độ dài trộn lẫn) hoặc `--mode synthetic` (decode cố định 512 token, so được với số đã công bố). **Tổng tok/s đọc từ bộ đếm `vllm:generation_tokens_total` của server** trong một cửa sổ ổn định, nên không bị lệch bởi đoạn khởi động và đoạn đuôi. Kết quả lưu ở `results/*.md` và `results/*.json`. |
| `sweep.sh [moe\|variants]` | Khởi động lại server cho từng ứng viên rồi bench 32 luồng: dò MoE backend (`auto cutlass flashinfer_cutlass triton marlin`) hoặc so FP8 với NVFP4. Tổng hợp vào `results/sweep-*.md`. |
| `tune_moe.sh` | Tune kernel Triton fused-MoE đúng shape E=128, N=768, fp8_w8a8 trên GB10. vLLM 0.34 **chưa có** file config tune sẵn cho shape này trên GB10. Kết quả nằm trong `moe-configs/` và được mount qua `VLLM_TUNED_CONFIG_FOLDER`. |
| `translate.py` | CLI dịch. Văn bản dài được cắt theo đoạn rồi gửi song song tối đa 32 request, ghép lại đúng thứ tự. Hỗ trợ `--terms`, `--style`, `--json`, `--context`, `--zh`. |
| `hymt3.py` | Module dùng chung (chỉ stdlib): prompt template copy nguyên văn từ model card, sampling mặc định, client streaming đo TTFT và tok/s. |
| `systemd/hy-mt3.service` | User unit, **không enable sẵn** vì sẽ tranh bộ nhớ với các model server khác lúc boot. |

## Vì sao cấu hình như vậy

| Flag | Giá trị | Lý do |
|---|---|---|
| model | FP8 chính thức | Gần bf16 nhất. Theo đo của alpha-x-ai trên GB10: KL 0.0084, top-1 khớp 98.35%. Bản NVFP4 nhanh hơn khoảng 20% nhưng lệch nhiều hơn khoảng 3 lần (KL 0.024). |
| `--max-num-seqs` | 32 | Đúng mục tiêu. Hy-MT2 cùng kiến trúc từng chạy 32 luồng ổn định trên GB10. |
| `--max-model-len` | 8192 | `max_context` khuyến nghị trong model card. KV nhỏ thì còn nhiều chỗ cho batch. |
| `--kv-cache-dtype` | fp8 | Checkpoint có sẵn `k_cache.scale`/`v_cache.scale` đã hiệu chỉnh (`kv_cache_scales.safetensors`, 96 tensor). vLLM 0.34 map các tên này cho HYV3 (`weight_utils.py`). Thời Hy-MT2, image cũ không đọc được scale nên phải để bf16; lỗi đó đã được sửa. KV fp8 chỉ tốn 48 KiB/token. Bản NVFP4 không có scale nên giữ `auto` (bf16). |
| `--gpu-memory-utilization` | 0.45 | Khoảng 54 GiB: 30.6 GB weights + khoảng 17 GiB KV (khoảng 370k token fp8, gấp 1.4 lần trường hợp xấu nhất 32 × 8192) + activation và CUDA graph. Phần còn lại để cho các process khác trên máy. |
| `--max-num-batched-tokens` | 16384 | Prefill theo chunk đủ lớn để nạp nhanh 32 prompt dịch mà không làm decode bị khựng lâu. |
| `--performance-mode` | throughput | Chế độ mới của vLLM 0.34: CUDA graph lớn hơn, kernel thiên về throughput khi concurrency cao. |
| `--async-scheduling` | bật | Bớt khoảng chờ giữa scheduler và GPU. |
| `--enable-prefix-caching` | bật | Mọi request dùng chung phần đầu prompt (template hướng dẫn dịch), nên tiết kiệm prefill. |
| `--reasoning-parser` | `hy_v3` | Chat template mặc định là `no_think` (đã kiểm: prompt kết thúc bằng `<think></think>` rỗng). Parser này tách phần suy nghĩ nếu client chủ động xin `reasoning_effort: low/high`. |
| `--generation-config vllm` + override | temp 0.7, top_p 1.0, top_k -1, rep 1.0, max 4096 | Sampling model card khuyến nghị cho bản 30B. Repo không có `generation_config.json`. Client vẫn ghi đè được theo từng request. |
| `--moe-backend` | auto | Tự chọn theo thứ tự ưu tiên của vLLM. Nếu backend được chọn lỗi trên sm_121 (thời Hy-MT2 từng bị `flashinfer_cutlass` lỗi ABI) thì đặt `MOE_BACKEND=triton` hoặc chạy `./sweep.sh`. |
| không dùng | speculative decoding, TP=2 | Hy-MT3 không có MTP head. Ở 32 luồng, spec decode làm giảm tổng throughput. Chia TP qua CX7 cho model 3B active thì thiệt nhiều hơn lợi. |

Những gì đã kiểm trên Spark mà **chưa cần nạp model**:
- vLLM 0.34 dựng engine config từ checkpoint thật cho cả hai bản (FP8: `quant fp8`, KV fp8; NVFP4: `compressed-tensors`, KV auto).
- Sampling mặc định nhận đúng.
- Chat template ra non-thinking.
- Cả 7 file đều đủ shard.
- Guard bộ nhớ chặn đúng khi một model khác đang chạy.
- Các client Python chạy đúng với một server giả lập.

## Số đo thật trên một DGX Spark (2026-11-30)

Tải dịch thật (`bench.py`, 20 prompt khác nhau, temperature 0.7, cửa sổ 60 s), tổng tok/s output theo bộ đếm của server:

| Cấu hình | 1 luồng | 16 luồng | 32 luồng | TTFT p50 @32 | Smoke |
|---|---|---|---|---|---|
| FP8, MoE `auto` (= FLASHINFER_CUTLASS) | 48.5 | 196.7 | 303.1 | 332 ms | 7/7 |
| FP8, MoE `triton` | 49.0 | 193.7 | 301.2 | 336 ms | – |
| FP8, MoE `marlin` | 49.3 | 194.8 | 303.4 | 327 ms | – |
| FP8, MoE `cutlass` | không khởi động được trên GB10 | | | | |
| **NVFP4 (alpha-x), MoE `auto` (FLASHINFER_CUTLASS NvFp4)** | **56.7** | **288.4** | **453.2** | **224 ms** | 7/7 |

Synthetic (decode cố định 512 token, FP8): 51.0 / 149.1 / 215.1 / 335.8 tok/s ở 1 / 8 / 16 / 32 luồng.

Rút ra:
- **Đổi MoE kernel không giúp gì.** Mọi backend chạy được đều cho cùng tốc độ, vì nút thắt là băng thông bộ nhớ (273 GB/s) khi đọc weights expert. Ở 16 luồng mỗi bước chạm khoảng 64% trong 128 expert, ở 32 luồng khoảng 87%. Số đo khớp với giới hạn tính từ băng thông. Không cần chạy `tune_moe.sh`.
- **NVFP4 tăng khoảng 50% ở 32 luồng**, vì weights expert nhẹ hơn một nửa nên mỗi bước đọc ít byte hơn. Đổi lại, bản này lệch khỏi bf16 nhiều hơn FP8 (theo alpha-x-ai: KL 0.024 so với 0.0084).
- **Số 298 tok/s ở 8 luồng của alpha-x-ai không tái lập được** với prompt đa dạng: đo được 149. Nhiều khả năng họ dùng cùng một prompt cho mọi luồng, nên các luồng route vào cùng expert.
- **Còn tăng tiếp được** bằng cách nâng concurrency (48/64 luồng thì số expert phải đọc gần như không tăng thêm) hoặc chạy thêm một bản trên Spark thứ hai.

## Tăng tốc khi giới hạn tối đa 64 luồng: speculative decoding bằng Hy-MT3-1.8B (2026-11-30)

Ở 64 luồng trở xuống, decode bị chặn bởi băng thông: mỗi bước gần như đọc hết weights expert nhưng chỉ sinh ra 1 token cho mỗi luồng, trong khi GPU còn dư nhiều compute (prefill đo được khoảng 9.750 tok/s, và chỉ chiếm khoảng 6–9% thời gian GPU). Speculative decoding tận dụng phần compute dư đó: mỗi lần đọc weights thì kiểm tra k token nháp cùng lúc.

- **Draft = `tencent/Hy-MT3-1.8B-FP8`.** Tokenizer giống hệt bản 30B: đủ 120.000 token gốc cùng id, cùng BPE merges, chỉ khác 13 special token (gồm `eos`). vLLM đòi `vocab_size` bằng nhau tuyệt đối, nên recipe dùng bản đã pad embedding 120818 → 120832 bằng các dòng 0 (`~/ai/hy-mt3/models/Hy-MT3-1.8B-FP8-vocab120832`). Bản gốc giữ nguyên.
- **Không mất chất lượng.** Rejection sampling của vLLM giữ nguyên phân phối của model 30B. Smoke test qua 7/7 ở mọi cấu hình.

Tổng tok/s output, tải dịch thật, server `MAX_NUM_SEQS=64`:

| Cấu hình | 32 luồng | 64 luồng | TTFT p50 @64 | Tỉ lệ chấp nhận draft |
|---|---|---|---|---|
| FP8, không draft | 303 | 510 | 385 ms | – |
| **FP8 + draft k=3 (mặc định mới)** | **521** | **895** | 621 ms | 72% |
| NVFP4, không draft | 458 | 705 | 282 ms | – |
| NVFP4 + draft k=2 | 639 | 1.020 | 455 ms | 79% |
| NVFP4 + draft k=3 | 674 | 1.077 | 522 ms | 73% |
| **NVFP4 + draft k=4 (nhanh nhất)** | **691** | **1.111** | 573 ms | 68% |
| NVFP4 + draft k=5 | 692 | 1.106 | 631 ms | 63% |
| NVFP4 + ngram k=3 | 363 | 560 | 342 ms | 0.4% (chậm hơn, loại) |

Bật / tắt:
```bash
./start.sh                                        # mặc định: FP8 + draft k=4, 64 seqs
VARIANT=nvfp4 SPEC_TOKENS=4 ./start.sh            # nhanh nhất: ~1.110 tok/s @64
SPEC_METHOD=none ./start.sh                       # tắt draft
```
Thử thêm các kỹ thuật của recipe Qwen3.8 Flash Next (đều với `MAX_NUM_SEQS=64`, đo ở 32/64 luồng):

| Thử nghiệm | 32 luồng | 64 luồng | Kết luận |
|---|---|---|---|
| NVFP4 + k=4 + `probabilistic` + `block` + ghim core X925 (`CPUSET=5-9,15-19`) | 690 | 1.105 | Không đổi so với 691 / 1.111: các tùy chọn này không tác dụng với kiểu draft model |
| FP8 + k=3, KV bf16 (`FLASH_ATTN`) + các tùy chọn trên | 488 | 819 | Chậm hơn KV fp8 + FlashInfer (521 / 895) |
| NVFP4 + k=4, chỉ 16 luồng | 404 @16 | – | Cơ sở để ước tính chạy 2 Spark × 16 luồng ≈ 800 tok/s @32 |

Qwen3.8 nhanh vì có sẵn **MTP head**: draft là một layer nhỏ gắn vào model chính, độ sâu nháp động tới 7. Hy-MT3 không có MTP, nên mỗi vòng phải chạy model 1.8B riêng k lần liên tiếp. Một Spark đạt tối đa khoảng 690 tok/s ở 32 luồng. Muốn vượt 700 ở 32 luồng thì có hai cách: chạy thêm một bản trên Spark thứ hai, hoặc train một EAGLE-3 head cho Hy-MT3 (việc lớn).

TensorFold chưa dùng được: engine không có họ `hy_v3` (chỉ có `hy4_flash`, kiến trúc khác) và trên HF chưa có bản EXL3 nào của Hy-MT3.

## MTP drafter tự train (AngelSpec), 2026-12-01

Head MTP 1 layer được train bằng AngelSpec trên 23.156 mẫu do chính Hy-MT3 FP8 sinh. Dữ liệu khoảng 60% là zh→vi (truyện mạng Trung Quốc, prompt thật của một pipeline dịch truyện, glossary), phần còn lại là OPUS nhiều chiều, JSON và câu ngắn. Train 1 epoch (961 bước, khoảng 7,7 giờ), colocated trên một GB10. Lúc chấm eval, `sim_acc_len` đạt 1,31, theo vị trí 75% / 54% / 37%. Toàn bộ hệ thống (dữ liệu, image, các bản vá, pipeline) nằm trong `mtp/`.

Benchmark trên **tải zh→vi thật** (`bench.py --prompts prompts_eval.jsonl --kinds transllm_real,novel_zh_vi`, chưa dùng để train), `MAX_NUM_SEQS=64`:

| Cấu hình | 32 luồng | 64 luồng | Chấp nhận theo vị trí |
|---|---|---|---|
| FP8, không draft | 328 | 519 | – |
| FP8 + draft 1.8B k=3 | 516 | 804 | 82 / 67 / 56% |
| **FP8 + MTP k=3** | **541** | **865** | 76 / 52 / 32% |

Lưu ý:
- **MTP chuyên zh→vi.** Chấp nhận ở vị trí 1: prompt thật của pipeline dịch truyện 77%, truyện 75%, OPUS nhiều chiều 47%, benchmark chung `bench.py` (chủ yếu dịch ra Trung, Nhật, Anh) 33–36%. Với tải nhiều chiều dịch, nên dùng draft 1.8B.
- Lần đo NVFP4 + draft k=4 trên tải này chỉ đạt 391/409 tok/s, vì KV BF16 không đủ cho prompt dịch truyện dài ở `GPU_UTIL` 0.45. Cần tăng `GPU_UTIL` rồi đo lại.
- Cách phục vụ: `VARIANT=fp8 FP8_DIR=Hy-MT3-30B-A3B-FP8-MTP-20261201 SPEC_METHOD=mtp SPEC_TOKENS=3 ./start.sh`.
- Các bài học khi train (loss, bộ nhớ, treo lúc tắt) và các công cụ chẩn đoán (`mtp/parity_test.py`, `mtp/probe_*.py`, `mtp/accept_by_set.py`) được ghi trong memory `hymt3-mtp-training` và trong từng file.

## Chọn cấu hình cuối, 2026-12-01 (bỏ MTP)

Head MTP chỉ nhanh hơn draft 1.8B khoảng 5% trên zh→vi, nhưng lại yếu ở các chiều dịch khác, nên đã bỏ. Đo lại ở 32 luồng, `GPU_UTIL` 0.70:

| Cấu hình | zh→vi (prompt dịch truyện dài) | Tải trộn |
|---|---|---|
| FP8 + draft 1.8B k=3 | 511 | 517 |
| **FP8 + draft 1.8B k=4 (mặc định mới)** | **519** | **542** |
| NVFP4 + draft 1.8B k=4 | 394 | 687 |

- **NVFP4 chậm trên prompt dài.** Bản NVFP4 không có scale KV hiệu chỉnh nên dùng KV BF16. Với 32 luồng × 6–8 nghìn token, mỗi bước decode đọc lượng KV gấp đôi so với KV FP8 của bản FP8.
- **NVFP4 dịch khác FP8 khá nhiều.** So với FP8 (40 đoạn zh→vi, greedy): chrF 87,7, thấp nhất 74,8, 0/40 đoạn giống hệt. Chỉ nên cân nhắc NVFP4 cho tải câu ngắn, nhiều chiều dịch.
- **Tăng `GPU_UTIL` từ 0.45 lên 0.70 không giúp FP8**, vì KV FP8 vốn đã đủ chỗ.
- **So chất lượng hai bản:** `tools/compare_outputs.py gen|chrf`.

## Lộ trình tối ưu đề xuất

1. `./start.sh && python3 smoke_test.py && python3 bench.py`: đo baseline.
2. ~~Dò MoE backend~~: đã đo, các backend ngang nhau, giữ `auto`.
3. ~~`tune_moe.sh`~~: không cần, vì nút thắt là băng thông chứ không phải kernel.
4. `./sweep.sh variants`: so FP8 với NVFP4 nếu cần thêm tốc độ. Nhớ chạy `smoke_test.py` và đọc bản dịch, vì NVFP4 lệch khỏi bf16 nhiều hơn.
5. Thử thêm: `MAX_NUM_SEQS=48 python3 bench.py -c 32 48`, `OPT_LEVEL=3`, `GPU_UTIL=0.55`.
6. Cần hơn khoảng 2 lần throughput: chạy thêm một bản giống hệt trên Spark thứ hai (data-parallel, mỗi máy một server, client gửi xen kẽ). Cách này tốt hơn TP=2 với model 3B active.

## Gọi API

```bash
curl -s http://<spark-ip>:8890/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "hy-mt3",
  "messages": [{"role": "user", "content": "Translate the following text into Vietnamese. Note that you should only output the translated result without any additional explanation:\n\nThe shipment arrives on Friday."}]
}'
python3 translate.py -t Vietnamese -f chapter.md -o chapter.vi.md     # dịch song song 32 đoạn
```

Theo model card: không có system prompt. Tên ngôn ngữ viết bằng tiếng Anh trong prompt tiếng Anh, bằng tiếng Trung trong prompt tiếng Trung. Nguồn tiếng Trung nên dùng `--zh`. Không gửi `reasoning_effort: "none"`; template chỉ nhận `no_think|low|high` và sẽ tự về `no_think`.

## Nguồn

- Model card `tencent/Hy-MT3-30B-A3B(-FP8)` và repo `Tencent-Hunyuan/Hy-MT3`: chỉ có README, train, TransRubric, không có recipe deploy.
- `alpha-x-ai/Hy-MT3-30B-A3B-NVFP4` (đo trên GB10 bằng vLLM 0.34) và `afanasjev/Hy-MT3-30B-A3B-NVFP4` (lệnh vLLM cho GB10 với 32 seqs).
- Mã nguồn vLLM v0.34.0: `models/hy_v3.py`, `model_loader/weight_utils.py` (map KV scale của HYV3), `fused_moe/oracle/fp8.py`, `layers/hpc/rope_norm.py` (đường HPC cần Tencent `hpc-ops`, image không có, nên không dùng).
- Second Brain: recipe Hy-MT2-30B-A3B-FP8 trên GB10 (hội thoại 2026-08-04), gồm 4 lỗi của image cũ và số đo 1/6/16/32 luồng.

## License

Code and documentation in this repo are released under the Apache License 2.0 (`LICENSE`). Model weights are not included: `tencent/Hy-MT3-*` are under Tencent's own license on Hugging Face, and the community NVFP4 build has its own terms. `mtp/docker/patch_angelspec.py` patches a pinned checkout of [Tencent/AngelSpec](https://github.com/Tencent/AngelSpec) at image build time. The checkout is not part of this repo; the patch script only quotes the few AngelSpec lines it uses as anchors.
