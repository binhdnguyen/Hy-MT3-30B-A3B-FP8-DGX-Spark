#!/usr/bin/env python3
"""Acceptance of the live speculative server on a given prompt set, grouped by kind/target.
  python3 mtp/accept_by_set.py prompts_eval.jsonl [-n 160] [-j 32]"""
import argparse, collections, json, os, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hymt3  # noqa: E402

def accepted():
    m = hymt3.get_text("/metrics")
    d = a = 0.0
    for line in m.splitlines():
        if line.startswith("vllm:spec_decode_num_drafts_total"):
            d += float(line.split()[-1])
        if line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total") and 'position="0"' in line:
            a += float(line.split()[-1])
    return d, a

ap = argparse.ArgumentParser(); ap.add_argument("prompts"); ap.add_argument("-n", type=int, default=160)
ap.add_argument("-j", type=int, default=32); ap.add_argument("--group", default="target_lang")
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.prompts)][: a.n]
groups = collections.defaultdict(list)
for r in rows:
    groups[r.get(a.group) or r.get("kind")].append(r)
for g, rs in sorted(groups.items(), key=lambda x: -len(x[1])):
    d0, a0 = accepted()
    def one(r):
        body = {"model": hymt3.MODEL, "messages": r["messages"], "max_tokens": 2048, **hymt3.SAMPLING}
        c = hymt3._conn(900); c.request("POST", "/v1/chat/completions", body=json.dumps(body),
                                        headers={"Content-Type": "application/json"}); c.getresponse().read(); c.close()
    with ThreadPoolExecutor(a.j) as ex:
        list(ex.map(one, rs))
    d1, a1 = accepted()
    print(f"{g:>12} n={len(rs):3d}  pos0 acceptance {(a1 - a0) / max(1, d1 - d0):.3f}  drafts {int(d1 - d0)}", flush=True)
