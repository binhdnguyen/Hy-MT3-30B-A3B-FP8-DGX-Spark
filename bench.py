#!/usr/bin/env python3
"""Concurrency sweep for Hy-MT3: aggregate ("sum") output tok/s, per-stream
decode tok/s, TTFT, requests/s.

Aggregate tok/s comes from the server's own counter (vllm:generation_tokens_total)
read over a steady-state window, so client overhead and the ramp-up/drain tails
do not distort it.

  python3 bench.py                         # real translation mix, c = 1 8 16 32
  python3 bench.py -c 32 48 64 -d 90       # push past the target
  python3 bench.py --mode synthetic        # fixed 512-token decodes (ignore_eos),
                                           # comparable to published GB10 numbers
  python3 bench.py --mode prefill --prefill-tokens 2000
                                           # prompt-processing capacity: long unique
                                           # prompts (no prefix-cache hits), 1 output token
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import threading
import time
import uuid

from hymt3 import CFG, MODEL, BASE_URL, build_prompt, chat, metric

# Mixed-length, mixed-direction translation workload.
CORPUS = [
    ("en", "The quarterly report shows that revenue from the Southeast Asian market grew by 18 percent, "
           "driven mainly by new distribution agreements in Vietnam and Thailand. However, rising "
           "logistics costs and currency fluctuations reduced the operating margin by two points. "
           "Management expects the situation to stabilise in the second half of the year once the "
           "new warehouse in Binh Duong becomes fully operational."),
    ("zh", "随着新能源汽车产业的快速发展，聚氨酯材料在汽车轻量化、座椅舒适性以及电池包密封等方面的应用不断扩大。"
           "我们公司计划在明年第一季度推出两款低气味、低VOC的新型组合料，并已与三家主机厂开展联合测试。"
           "初步结果显示，新配方在耐老化性能上比现有产品提高约百分之二十，同时生产成本基本持平。"),
    ("vi", "Kính gửi Quý khách hàng, chúng tôi xin thông báo lịch nghỉ Tết Nguyên đán năm nay bắt đầu từ ngày "
           "25 tháng Chạp đến hết mùng 6 tháng Giêng. Trong thời gian này, bộ phận chăm sóc khách hàng vẫn "
           "tiếp nhận yêu cầu qua email và sẽ phản hồi chậm nhất trong vòng 24 giờ. Các đơn hàng đặt sau "
           "ngày 20 tháng Chạp sẽ được giao sau kỳ nghỉ."),
    ("ja", "本製品をご使用になる前に、必ず取扱説明書をよくお読みください。高温多湿の場所での保管は避け、"
           "開封後はできるだけ早くお使いください。万一、皮膚に付着した場合は、直ちに大量の水で洗い流してください。"),
    ("en", "Click Save to keep your changes."),
    ("en", "Please confirm the delivery address before 5 p.m. today so we can book the truck."),
    ("zh", "这批货物已经通过海关检验，预计周四到达海防港。"),
    ("en", "Once upon a time, in a village at the edge of a great forest, there lived an old woodcutter "
           "and his granddaughter. Every morning they walked together to the river, where the old man "
           "told her stories about the spirits who guarded the trees. One winter, when the snow was deeper "
           "than anyone could remember, the girl went into the forest alone to find the oldest tree of all, "
           "because her grandfather had fallen ill and the stories said its bark could cure any fever. "
           "She walked until the sun disappeared behind the mountains, and the forest grew so quiet that "
           "she could hear her own heartbeat."),
]
TARGETS = {"en": ["Vietnamese", "Chinese", "Japanese"], "zh": ["Vietnamese", "English"],
           "vi": ["English", "Chinese"], "ja": ["Vietnamese", "English"]}


def workload():
    items = []
    for src, text in CORPUS:
        for tgt in TARGETS[src]:
            items.append(build_prompt(text, tgt, zh=(src == "zh")))
    return items


def long_text(n_tokens: int) -> str:
    """Roughly n_tokens of mixed-language source text (~3.2 chars/token on this mix)."""
    body, i = [], 0
    while sum(len(b) for b in body) < n_tokens * 3.2:
        body.append(CORPUS[i % len(CORPUS)][1])
        i += 1
    return "\n\n".join(body)


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def run_level(c: int, prompts, args) -> dict:
    stop = threading.Event()
    done: list = []
    lock = threading.Lock()
    extra = {}
    if args.mode == "synthetic":
        extra = {"ignore_eos": True, "min_tokens": args.out_tokens}
    max_tokens = {"synthetic": args.out_tokens, "prefill": 1}.get(args.mode, 2048)
    big = long_text(args.prefill_tokens) if args.mode == "prefill" else ""

    def worker(i: int):
        k = i
        while not stop.is_set():
            if args.mode == "prefill":   # unique head defeats the prefix cache
                prompt = build_prompt(f"[{uuid.uuid4().hex}]\n{big}", "Vietnamese")
            else:
                prompt = prompts[k % len(prompts)]
            r = chat(prompt, max_tokens=max_tokens, **extra)
            k += c
            with lock:
                done.append(r)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(c)]
    for t in threads:
        t.start()
    time.sleep(args.warmup)
    g0, p0, t0 = metric("vllm:generation_tokens_total"), metric("vllm:prompt_tokens_total"), time.perf_counter()
    run0 = []
    deadline = t0 + args.duration
    while time.perf_counter() < deadline:
        time.sleep(min(2.0, max(0.0, deadline - time.perf_counter())))
        try:
            run0.append(metric("vllm:num_requests_running"))
        except Exception:  # noqa: BLE001
            pass
    g1, p1, t1 = metric("vllm:generation_tokens_total"), metric("vllm:prompt_tokens_total"), time.perf_counter()
    stop.set()
    for t in threads:
        t.join(timeout=900)

    win = [r for r in done if r.t_start >= t0 - 1 and r.t_end <= t1 + 1 and not r.error]
    errs = [r.error for r in done if r.error]
    ttfts = [r.ttft for r in win if r.ttft is not None]
    dtps = [r.decode_tps for r in win if r.decode_tps]
    span = t1 - t0
    return {
        "concurrency": c,
        "sum_out_tok_s": (g1 - g0) / span,
        "sum_prompt_tok_s": (p1 - p0) / span,
        "req_s": len(win) / span,
        "per_stream_decode_tok_s_p50": pct(dtps, 50),
        "ttft_p50_ms": pct(ttfts, 50) * 1000,
        "ttft_p95_ms": pct(ttfts, 95) * 1000,
        "avg_running": st.mean(run0) if run0 else float("nan"),
        "completed_in_window": len(win),
        "errors": len(errs),
        "first_error": errs[0] if errs else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--concurrency", type=int, nargs="+", default=[1, 8, 16, 32])
    ap.add_argument("-d", "--duration", type=float, default=60, help="measured window per level (s)")
    ap.add_argument("-w", "--warmup", type=float, default=15, help="ramp-up before the window (s)")
    ap.add_argument("--mode", choices=["real", "synthetic", "prefill"], default="real")
    ap.add_argument("--prefill-tokens", type=int, default=2000, help="prefill mode prompt length")
    ap.add_argument("--out-tokens", type=int, default=512, help="synthetic mode decode length")
    ap.add_argument("--prompts", help="JSONL with a 'messages' list per row (e.g. held-out production / zh->vi "
                    "prompts from mtp/build_prompts.py) instead of the built-in mixed workload")
    ap.add_argument("--kinds", default="", help="with --prompts: keep only these comma-separated 'kind' values")
    ap.add_argument("--tag", default=os.environ.get("VARIANT", CFG.get("VARIANT", "fp8")))
    args = ap.parse_args()

    if args.prompts:
        kinds = {k for k in args.kinds.split(",") if k}
        prompts = [r["messages"] for r in map(json.loads, open(args.prompts, encoding="utf-8"))
                   if not kinds or r.get("kind") in kinds]
    else:
        prompts = workload()
    print(f"bench {BASE_URL} model={MODEL} mode={args.mode} tag={args.tag} "
          f"window={args.duration:.0f}s warmup={args.warmup:.0f}s prompts={len(prompts)}")
    rows = []
    hdr = f"{'c':>4} {'sum out tok/s':>14} {'prompt tok/s':>13} {'req/s':>7} {'stream tok/s':>13} " \
          f"{'TTFT p50':>9} {'TTFT p95':>9} {'running':>8} {'err':>4}"
    print(hdr)
    for c in args.concurrency:
        r = run_level(c, prompts, args)
        rows.append(r)
        print(f"{c:>4} {r['sum_out_tok_s']:>14.1f} {r['sum_prompt_tok_s']:>13.1f} {r['req_s']:>7.2f} "
              f"{r['per_stream_decode_tok_s_p50']:>13.1f} {r['ttft_p50_ms']:>8.0f}ms {r['ttft_p95_ms']:>8.0f}ms "
              f"{r['avg_running']:>8.1f} {r['errors']:>4}", flush=True)
        if r["first_error"]:
            print("     first error:", r["first_error"][:200])

    os.makedirs("results", exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = f"results/bench-{args.tag}-{args.mode}-{stamp}"
    meta = {k: CFG.get(k) for k in ("IMAGE", "VARIANT", "MAX_NUM_SEQS", "MAX_MODEL_LEN", "KV_CACHE_DTYPE",
                                    "GPU_UTIL", "MOE_BACKEND", "MAX_NUM_BATCHED_TOKENS", "SPEC_METHOD", "SPEC_TOKENS")}
    json.dump({"meta": meta, "args": vars(args), "rows": rows}, open(base + ".json", "w"), indent=2)
    with open(base + ".md", "w") as f:
        f.write(f"# Hy-MT3 bench {args.tag} / {args.mode} / {stamp}\n\n`{json.dumps(meta)}`\n\n")
        f.write("| c | sum out tok/s | prompt tok/s | req/s | per-stream tok/s p50 | TTFT p50 ms | TTFT p95 ms | errors |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['concurrency']} | {r['sum_out_tok_s']:.1f} | {r['sum_prompt_tok_s']:.1f} | "
                    f"{r['req_s']:.2f} | {r['per_stream_decode_tok_s_p50']:.1f} | {r['ttft_p50_ms']:.0f} | "
                    f"{r['ttft_p95_ms']:.0f} | {r['errors']} |\n")
    print(f"saved {base}.md / .json")


if __name__ == "__main__":
    main()
