#!/usr/bin/env python3
"""Generate the assistant side of the MTP distillation set with Hy-MT3 itself.

Reads prompts_*.jsonl from build_prompts.py, sends each to the running server
(HYMT3_URL, default from config.env) at high concurrency with the deployment
sampling (temperature 0.7, top_p 1.0, top_k -1), and appends
  {"id","kind","target_lang","conversations":[...prompt msgs..., {"role":"assistant",...}],
   "finish_reason","prompt_tokens","completion_tokens","ok","reject"}
to <name>.gen.jsonl. Resumable: ids already in the output are skipped.
Then writes <name>.angelspec.jsonl with only the accepted rows (AngelSpec format).

  python3 mtp/gen_responses.py ~/ai/hy-mt3/mtp/data/prompts_train.jsonl -j 256
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hymt3  # noqa: E402

CJK = re.compile(r"[぀-ヿ一-鿿가-힯]")
CJK_TARGETS = {"zh", "ja", "ko", "Chinese", "Japanese", "Korean", "Traditional Chinese"}


def call(messages, max_tokens):
    """Non-streaming chat call with the full message list (system turns allowed)."""
    body = {"model": hymt3.MODEL, "messages": messages, "max_tokens": max_tokens, **hymt3.SAMPLING}
    c = hymt3._conn(1800)
    c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    raw = r.read()
    c.close()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {raw[:200]!r}")
    d = json.loads(raw)
    ch = d["choices"][0]
    return ch["message"].get("content") or "", ch.get("finish_reason"), d["usage"]


def judge(row, text, finish):
    if finish != "stop":
        return f"finish={finish}"
    t = text.strip()
    if not t:
        return "empty"
    if "<think" in t or "</think" in t:
        return "think-leak"
    if row.get("target_lang") not in CJK_TARGETS and len(CJK.findall(t)) > 3:
        return "cjk-in-output"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("-j", "--jobs", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="hard cap; per prompt the cap is 1.6 x source chars + 64 (loops end early)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompts (smoke run)")
    a = ap.parse_args()

    base = a.prompts[:-len(".jsonl")] if a.prompts.endswith(".jsonl") else a.prompts
    out_path, final_path = base + ".gen.jsonl", base + ".angelspec.jsonl"
    rows = [json.loads(l) for l in open(a.prompts, encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except Exception:  # noqa: BLE001 - a torn last line from a crash
                pass
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} prompts, {len(done)} done, {len(todo)} to go -> {out_path}", flush=True)

    lock = threading.Lock()
    stats = {"n": 0, "ok": 0, "tok": 0, "err": 0}
    t0 = time.time()
    fo = open(out_path, "a", encoding="utf-8")

    def work(r):
        text, finish, usage = "", None, {}
        for attempt in range(3):
            try:
                chars = len(r["messages"][-1]["content"])
                cap = a.max_tokens if r["kind"] == "transllm_real" else min(a.max_tokens, int(1.6 * chars) + 64)
                text, finish, usage = call(r["messages"], cap)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    with lock:
                        stats["err"] += 1
                    print("error", r["id"], e, file=sys.stderr, flush=True)
                    return
                time.sleep(5 * (attempt + 1))
        reject = judge(r, text, finish)
        rec = {"id": r["id"], "kind": r["kind"], "target_lang": r.get("target_lang"),
               "conversations": r["messages"] + [{"role": "assistant", "content": text}],
               "finish_reason": finish, "prompt_tokens": usage.get("prompt_tokens"),
               "completion_tokens": usage.get("completion_tokens"), "ok": reject is None, "reject": reject}
        with lock:
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            stats["n"] += 1
            stats["ok"] += reject is None
            stats["tok"] += usage.get("completion_tokens") or 0
            if stats["n"] % 200 == 0:
                el = time.time() - t0
                left = (len(todo) - stats["n"]) * el / stats["n"]
                print(f"{stats['n']}/{len(todo)} ok={stats['ok']} err={stats['err']} "
                      f"{stats['tok']/el:.0f} tok/s  eta {left/3600:.1f} h", flush=True)

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(work, todo))
    fo.close()

    kept = rej = 0
    from collections import Counter
    why = Counter()
    seen = set()
    with open(final_path, "w", encoding="utf-8") as f:
        for l in open(out_path, encoding="utf-8"):
            try:
                rec = json.loads(l)
            except Exception:  # noqa: BLE001
                continue
            if rec["id"] in seen:
                continue
            seen.add(rec["id"])
            if rec["ok"]:
                f.write(json.dumps({"id": rec["id"], "conversations": rec["conversations"]}, ensure_ascii=False) + "\n")
                kept += 1
            else:
                rej += 1
                why[rec["reject"]] += 1
    print(f"done in {(time.time()-t0)/3600:.2f} h: kept {kept}, rejected {rej} {dict(why)} -> {final_path}")


if __name__ == "__main__":
    main()
