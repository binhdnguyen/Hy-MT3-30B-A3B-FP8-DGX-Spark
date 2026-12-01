#!/usr/bin/env python3
"""Functional smoke test: every model-card prompt type, plus checks that matter
for production translation (no <think> leak, no off-target script, placeholders
kept, JSON still valid, finish_reason == stop). Exit code 1 on any failure."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from hymt3 import CJK_RE, MODEL, BASE_URL, build_prompt, chat, get_json

CASES = [
    {"name": "en->vi default",
     "prompt": build_prompt("The shipment was delayed by heavy rain, but the customer agreed to "
                            "accept partial delivery on Friday.", "Vietnamese"),
     "checks": ["no_cjk", "has_vi_diacritics"]},
    {"name": "zh->vi default (zh prompt)",
     "prompt": build_prompt("由于原材料价格上涨，我们不得不将报价上调百分之五，请贵公司理解。",
                            "Vietnamese", zh=True),
     "checks": ["no_cjk", "has_vi_diacritics", "contains:5"]},
    {"name": "vi->en default",
     "prompt": build_prompt("Chúng tôi sẽ gửi báo giá chính thức trước 17 giờ chiều thứ Sáu tuần này.",
                            "English"),
     "checks": ["no_cjk", "contains_any:Friday|friday"]},
    {"name": "terminology",
     "prompt": build_prompt("请把聚醚多元醇的样品寄给客户。", "Vietnamese",
                            kind="terms", terms={"聚醚多元醇": "polyether polyol"}),
     "checks": ["no_cjk", "contains:polyether polyol"]},
    {"name": "style",
     "prompt": build_prompt("Thanks for your order! We'll ship it tomorrow.", "Vietnamese",
                            kind="style", style="formal business letter"),
     "checks": ["no_cjk", "has_vi_diacritics"]},
    {"name": "structured JSON + placeholders",
     "prompt": build_prompt(json.dumps({"title": "Welcome back, {name}!",
                                        "body": "You have %d new messages.",
                                        "button": {"label": "Open inbox", "id": "btn_inbox"}},
                                       ensure_ascii=False, indent=2),
                            "Vietnamese", kind="structured", fmt="JSON"),
     "checks": ["json_same_keys", "contains:{name}", "contains:%d", "contains:btn_inbox"]},
    {"name": "delimiters",
     "prompt": build_prompt("Red apple|Green pear|Yellow banana", "Vietnamese", kind="delimiters"),
     "checks": ["count:|:2"]},
]

SRC_JSON_KEYS = None


def _keys(o, p=""):
    if isinstance(o, dict):
        out = set()
        for k, v in o.items():
            out |= {p + k} | _keys(v, p + k + ".")
        return out
    return set()


def check(case, res) -> list[str]:
    errs = []
    t = res.text.strip()
    if res.error:
        return [res.error]
    if res.finish_reason != "stop":
        errs.append(f"finish_reason={res.finish_reason}")
    if "<think" in t or "</think" in t or res.extra.get("reasoning"):
        errs.append("thinking leaked into output")
    if not t:
        errs.append("empty output")
    for c in case["checks"]:
        if c == "no_cjk" and CJK_RE.search(t):
            errs.append("CJK characters in non-CJK target (off-target)")
        elif c == "has_vi_diacritics" and not any(ch in t for ch in "ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệ"):
            errs.append("no Vietnamese diacritics")
        elif c.startswith("contains:") and c[9:] not in t:
            errs.append(f"missing {c[9:]!r}")
        elif c.startswith("contains_any:") and not any(x in t for x in c[13:].split("|")):
            errs.append(f"missing any of {c[13:]!r}")
        elif c.startswith("count:"):
            _, sym, n = c.split(":")
            if t.count(sym) != int(n):
                errs.append(f"{sym!r} count {t.count(sym)} != {n}")
        elif c == "json_same_keys":
            body = t.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                out = json.loads(body)
                src = json.loads(case["prompt"].split("### Source Data\n", 1)[1])
                if _keys(out) != _keys(src):
                    errs.append(f"JSON keys changed: {_keys(out) ^ _keys(src)}")
            except json.JSONDecodeError as e:
                errs.append(f"output is not valid JSON ({e})")
    return errs


def main() -> int:
    models = [m["id"] for m in get_json("/v1/models")["data"]]
    print(f"server {BASE_URL}  models {models}")
    if MODEL not in models:
        print(f"FAIL: served model {MODEL!r} not listed")
        return 1
    with ThreadPoolExecutor(len(CASES)) as ex:
        results = list(ex.map(lambda c: chat(c["prompt"], max_tokens=1024), CASES))
    fails = 0
    for case, res in zip(CASES, results):
        errs = check(case, res)
        fails += bool(errs)
        status = "PASS" if not errs else "FAIL"
        ttft = f"{res.ttft*1000:.0f}ms" if res.ttft else "-"
        print(f"\n[{status}] {case['name']}  ({res.completion_tokens} tok, ttft {ttft})")
        print("  " + res.text.strip().replace("\n", "\n  ")[:600])
        for e in errs:
            print(f"  !! {e}")
    print(f"\n{len(CASES) - fails}/{len(CASES)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
