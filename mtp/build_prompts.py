#!/usr/bin/env python3
"""Build the prompt set for MTP-drafter distillation (responses come later from
Hy-MT3 itself, see gen_responses.py).

Inputs (RAW, default ~/ai/hy-mt3/mtp/raw):
  novel_sources/<novel>.txt   Chinese web-novel sources (private corpus, not included)
  glossary/<novel>.jsonl      {"source","target"} terms
  transllm_prompts.jsonl      real requests of a production novel-translation pipeline (private, not included)
                              {"id","novel","chapter","messages"}
  opus100/<pair>/train-*.parquet
Outputs (OUT, default ~/ai/hy-mt3/mtp/data): prompts_train.jsonl, prompts_eval.jsonl
  one row: {"id","kind","messages":[...],"target_lang"}

Held out for eval: the last 3% of every novel's text, the last 3% of chapters of
every novel's real prompts, and a disjoint row range of each OPUS pair.
Run inside the vLLM image with PYTHONPATH=<pylib>:<recipe> (needs pyarrow).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hymt3 import ZH_LANG, build_prompt  # noqa: E402

LANG = {"en": "English", "vi": "Vietnamese", "zh": "Chinese", "ja": "Japanese", "ko": "Korean",
        "th": "Thai", "id": "Indonesian", "fr": "French", "de": "German", "ru": "Russian", "es": "Spanish"}
ZH_LANG.update({"English": "英语", "Vietnamese": "越南语", "Japanese": "日语", "Korean": "韩语",
                "Thai": "泰语", "Indonesian": "印尼语", "French": "法语", "German": "德语",
                "Russian": "俄语", "Spanish": "西班牙语", "Chinese": "中文"})
CJK = re.compile(r"[一-鿿]")

# (pair dir, source column, target language code, train count)
OPUS_PLAN = [
    ("en-vi", "en", "vi", 1500), ("en-vi", "vi", "en", 1000),
    ("en-zh", "zh", "vi", 600), ("en-zh", "zh", "en", 500), ("en-zh", "en", "zh", 400),
    ("en-ja", "ja", "vi", 300), ("en-ja", "ja", "en", 200), ("en-ja", "en", "ja", 150),
    ("en-ko", "ko", "vi", 200), ("en-ko", "en", "ko", 100),
    ("en-th", "th", "vi", 200), ("en-th", "en", "th", 100),
    ("en-id", "id", "vi", 150), ("en-fr", "fr", "vi", 120), ("de-en", "de", "vi", 120),
    ("en-es", "es", "vi", 110), ("en-ru", "ru", "vi", 120), ("en-fr", "en", "fr", 80),
]
STYLES = ["formal business letter", "casual and friendly", "concise technical documentation",
          "marketing copy, lively", "literary, preserve the original tone", "polite customer service",
          "văn phong trang trọng", "news report"]
PLACEHOLDERS = ["{name}", "%d", "%s", "{{count}}", "${user}", "{0}", "<b>", "</b>", "%1$s"]


def msgs(prompt: str):
    return [{"role": "user", "content": prompt}]


def load_opus(raw: str, pair: str):
    import pyarrow.parquet as pq
    rows = []
    for f in sorted(glob.glob(f"{raw}/opus100/{pair}/train-*.parquet")):
        t = pq.read_table(f).column("translation").to_pylist()
        rows.extend(t)
    return rows


_LINES: dict[int, list[str]] = {}


def novel_chunks(text: str, rng: random.Random, n: int, lo: int, hi: int):
    """n random chunks cut on line boundaries, length in [lo, hi] chars."""
    lines = _LINES.get(id(text))
    if lines is None:
        lines = _LINES[id(text)] = [l for l in text.split("\n") if l.strip()]
    out, tries = [], 0
    while len(out) < n and tries < n * 20 and lines:
        tries += 1
        want = int(rng.triangular(lo, hi, (lo + hi) / 3))
        i = rng.randrange(len(lines))
        buf, j, size = [], i, 0
        while j < len(lines) and size < want:
            buf.append(lines[j])
            size += len(lines[j])
            j += 1
        chunk = "\n".join(buf).strip()
        if len(CJK.findall(chunk)) >= 0.3 * len(chunk) and len(chunk) >= lo // 2:
            out.append(chunk)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.expanduser("~/ai/hy-mt3/mtp/raw"))
    ap.add_argument("--out", default=os.path.expanduser("~/ai/hy-mt3/mtp/data"))
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every train count")
    ap.add_argument("--seed", type=int, default=20261130)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    S = lambda n: max(1, int(n * a.scale))  # noqa: E731
    os.makedirs(a.out, exist_ok=True)
    train, evals = [], []

    # ---- novels: split each text 97% train / 3% eval -------------------------
    novels = {}
    for f in sorted(glob.glob(f"{a.raw}/novel_sources/*.txt")):
        t = open(f, encoding="utf-8").read()
        cut = int(len(t) * 0.97)
        novels[os.path.basename(f)[:-4]] = (t[:cut], t[cut:])
    gloss = {}
    for f in glob.glob(f"{a.raw}/glossary/*.jsonl"):
        gloss[os.path.basename(f)[:-6]] = [json.loads(l) for l in open(f, encoding="utf-8")]
    names = sorted(novels)
    weights = [len(novels[n][0]) ** 0.5 for n in names]  # big novels count more, not linearly

    def pick_novel():
        return rng.choices(names, weights)[0]

    # 1) plain zh->vi chunks, Chinese template 70% / English template 30%
    for k in range(S(10000)):
        nv = pick_novel()
        c = novel_chunks(novels[nv][0], rng, 1, 200, 2600)
        if not c:
            continue
        zh = rng.random() < 0.7
        train.append({"id": f"nov-{k}", "kind": "novel_zh_vi", "target_lang": "vi",
                      "messages": msgs(build_prompt(c[0], "Vietnamese", zh=zh))})
    for k, nv in enumerate(names * 34):
        c = novel_chunks(novels[nv][1], rng, 1, 300, 2400)
        if c and len([e for e in evals if e["kind"] == "novel_zh_vi"]) < 300:
            evals.append({"id": f"ev-nov-{k}", "kind": "novel_zh_vi", "target_lang": "vi",
                          "messages": msgs(build_prompt(c[0], "Vietnamese", zh=rng.random() < 0.7))})

    # 2) glossary (terminology) prompts: terms that actually occur in the chunk
    made = 0
    while made < S(1500):
        nv = pick_novel()
        terms = gloss.get(nv) or []
        c = novel_chunks(novels[nv][0], rng, 1, 300, 2000)
        if not c or not terms:
            continue
        hits = [t for t in terms if t["source"] in c[0]]
        if len(hits) < 2:
            continue
        rng.shuffle(hits)
        tm = {t["source"]: t["target"] for t in hits[:8]}
        train.append({"id": f"term-{made}", "kind": "novel_terms", "target_lang": "vi",
                      "messages": msgs(build_prompt(c[0], "Vietnamese", "terms", terms=tm, zh=rng.random() < 0.5))})
        made += 1

    # 3) style / context prompts on novel text
    for k in range(S(500)):
        nv = pick_novel()
        c = novel_chunks(novels[nv][0], rng, 1, 200, 1500)
        if not c:
            continue
        if k % 2:
            p = build_prompt(c[0], "Vietnamese", "style", style=rng.choice(STYLES), zh=rng.random() < 0.4)
        else:
            p = build_prompt(c[0], "Vietnamese", "context",
                             background=f"Đây là một đoạn trong tiểu thuyết mạng Trung Quốc ({nv.replace('_', ' ')}).")
        train.append({"id": f"sty-{k}", "kind": "novel_style_ctx", "target_lang": "vi", "messages": msgs(p)})

    # 4) real production requests (system + user), held out by last 3% chapters
    real = [json.loads(l) for l in open(f"{a.raw}/transllm_prompts.jsonl", encoding="utf-8")]
    by_nv = {}
    for r in real:
        by_nv.setdefault(r["novel"], []).append(r)
    real_train, real_eval = [], []
    for nv, rs in by_nv.items():
        chs = sorted({r["chapter"] for r in rs if r["chapter"] is not None})
        cut = chs[int(len(chs) * 0.97)] if chs else 10**9
        for r in rs:
            (real_eval if (r["chapter"] or 0) >= cut else real_train).append(r)
    rng.shuffle(real_train)
    rng.shuffle(real_eval)
    for r in real_train[:S(4000)]:
        train.append({"id": r["id"], "kind": "transllm_real", "target_lang": "vi", "messages": r["messages"]})
    for r in real_eval[:150]:
        evals.append({"id": "ev-" + r["id"], "kind": "transllm_real", "target_lang": "vi", "messages": r["messages"]})

    # 5) OPUS-100 multi-direction paragraphs (1-6 consecutive lines); rows [0, 90%) train, rest eval
    cache = {}
    ev_left = 150
    for pair, src, tgt, n in OPUS_PLAN:
        rows = cache.setdefault(pair, load_opus(a.raw, pair))
        split = int(len(rows) * 0.9)
        for k in range(S(n)):
            i = rng.randrange(split - 8)
            m = rng.choice([1, 1, 2, 3, 4, 6])
            text = "\n".join(rows[i + j][src] for j in range(m)).strip()
            if len(text) < 8:
                continue
            zh = src == "zh" and rng.random() < 0.6
            train.append({"id": f"opus-{pair}-{src}{tgt}-{k}", "kind": "opus", "target_lang": tgt,
                          "messages": msgs(build_prompt(text, LANG[tgt], zh=zh))})
        for k in range(min(ev_left, 9)):
            i = rng.randrange(split, len(rows) - 8)
            text = "\n".join(rows[i + j][src] for j in range(rng.choice([1, 2, 4]))).strip()
            evals.append({"id": f"ev-opus-{pair}-{src}{tgt}-{k}", "kind": "opus", "target_lang": tgt,
                          "messages": msgs(build_prompt(text, LANG[tgt]))})
            ev_left -= 1

    # 6) short single sentences
    for k in range(S(700)):
        pair, src, tgt, _ = rng.choice(OPUS_PLAN)
        rows = cache[pair]
        s = rows[rng.randrange(int(len(rows) * 0.9))][src].strip()
        if not (3 <= len(s) <= 80):
            continue
        train.append({"id": f"short-{k}", "kind": "short", "target_lang": tgt,
                      "messages": msgs(build_prompt(s, LANG[tgt], zh=(src == "zh" and rng.random() < 0.5)))})

    # 7) structured JSON with placeholders, and delimiter-preserving prompts
    envi, enzh = cache["en-vi"], cache["en-zh"]
    keys = ["title", "subtitle", "body", "button", "label", "hint", "error", "success", "tooltip", "footer"]
    for k in range(S(1000)):
        rows = rng.choice([envi, enzh])
        src = rng.choice(["en", "en", "vi" if rows is envi else "zh"])
        obj = {}
        for key in rng.sample(keys, rng.randint(2, 6)):
            s = rows[rng.randrange(int(len(rows) * 0.9))][src].strip()[:120]
            if rng.random() < 0.5:
                ph = rng.choice(PLACEHOLDERS)
                s = f"{s} {ph}" if rng.random() < 0.5 else f"{ph} {s}"
            obj[key] = s
        if rng.random() < 0.3:
            obj["meta"] = {"id": f"btn_{k}", "action": rng.choice(["submit", "cancel", "open"])}
        tgt = rng.choice(["Vietnamese", "Vietnamese", "English", "Chinese", "Japanese"])
        if (src == "en" and tgt == "English") or (src == "zh" and tgt == "Chinese"):
            tgt = "Vietnamese"
        train.append({"id": f"json-{k}", "kind": "structured", "target_lang": tgt,
                      "messages": msgs(build_prompt(json.dumps(obj, ensure_ascii=False, indent=2), tgt,
                                                    "structured", fmt="JSON"))})
    for k in range(S(300)):
        rows = rng.choice([envi, enzh])
        src = rng.choice(["en", "vi" if rows is envi else "zh"])
        parts = [rows[rng.randrange(int(len(rows) * 0.9))][src].strip()[:80] for _ in range(rng.randint(3, 6))]
        sep = rng.choice(["|", " | ", "\t", "<sep>", "||"])
        tgt = "English" if src == "vi" else "Vietnamese"
        train.append({"id": f"delim-{k}", "kind": "delimiters", "target_lang": tgt,
                      "messages": msgs(build_prompt(sep.join(parts), tgt, "delimiters"))})

    rng.shuffle(train)
    for name, rows in (("prompts_train.jsonl", train), ("prompts_eval.jsonl", evals)):
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("train", len(train), dict(Counter(r["kind"] for r in train)))
    print("eval ", len(evals), dict(Counter(r["kind"] for r in evals)))


if __name__ == "__main__":
    main()
