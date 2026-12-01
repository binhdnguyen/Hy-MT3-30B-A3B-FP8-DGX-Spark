#!/usr/bin/env python3
"""Greedy translations of N held-out prompts from the live server -> JSONL, or compare two
such files with chrF (character 6-gram F2, stdlib).
  python3 tools/compare_outputs.py gen  prompts.jsonl out.jsonl [-n 40] [--kinds a,b]
  python3 tools/compare_outputs.py chrf a.jsonl b.jsonl"""
import argparse, json, os, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hymt3  # noqa: E402

def chrf(hyp, ref, n=6, beta=2.0):
    p = r = 0.0
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        g = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        m = sum((h & g).values())
        p += m / max(1, sum(h.values())); r += m / max(1, sum(g.values()))
    p, r = p / n, r / n
    return 0.0 if p + r == 0 else (1 + beta**2) * p * r / (beta**2 * p + r) * 100

ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("-n", type=int, default=40); ap.add_argument("--kinds", default="")
x = ap.parse_args()
if x.cmd == "gen":
    kinds = {k for k in x.kinds.split(",") if k}
    rows = [r for r in map(json.loads, open(x.a)) if not kinds or r.get("kind") in kinds][: x.n]
    def one(r):
        res = hymt3.chat(r["messages"], max_tokens=4096, stream=False, temperature=0.0)
        return {"id": r["id"], "text": res.text, "error": res.error}
    with ThreadPoolExecutor(16) as ex:
        outs = list(ex.map(one, rows))
    with open(x.b, "w") as f:
        for o in outs:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"wrote {len(outs)} -> {x.b}")
else:
    A = {o["id"]: o["text"] for o in map(json.loads, open(x.a))}
    B = {o["id"]: o["text"] for o in map(json.loads, open(x.b))}
    ids = [i for i in A if i in B]
    s = [chrf(B[i], A[i]) for i in ids]
    same = sum(A[i].strip() == B[i].strip() for i in ids)
    print(f"{len(ids)} pairs: chrF(b vs a) mean {sum(s)/len(s):.1f}, min {min(s):.1f}; identical {same}/{len(ids)}")
