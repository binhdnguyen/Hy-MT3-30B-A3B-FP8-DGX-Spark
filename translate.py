#!/usr/bin/env python3
"""Translate text or a whole file with Hy-MT3.

  python3 translate.py -t Vietnamese "The shipment arrives on Friday."
  echo "由于原材料价格上涨…" | python3 translate.py -t Vietnamese --zh
  python3 translate.py -t Vietnamese -f doc.md -o doc.vi.md -j 32
  python3 translate.py -t English --terms "polyol=polyol,聚醚=polyether" "…"
  python3 translate.py -t Vietnamese --style "casual, friendly" "…"
  python3 translate.py -t Vietnamese --json -f strings.json

A file is split on blank lines into paragraph chunks (merged up to --chunk-chars)
and translated in parallel (-j, default = server MAX_NUM_SEQS), then reassembled
in order, so a long document uses the whole 32-request batch.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from hymt3 import CFG, build_prompt, chat


def chunks(text: str, limit: int) -> list[str]:
    paras, out, cur = text.split("\n\n"), [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > limit:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="text to translate (default: stdin)")
    ap.add_argument("-t", "--target", required=True, help="target language, English name (e.g. Vietnamese)")
    ap.add_argument("-f", "--file")
    ap.add_argument("-o", "--out")
    ap.add_argument("-j", "--jobs", type=int, default=int(CFG.get("MAX_NUM_SEQS", 32)))
    ap.add_argument("--chunk-chars", type=int, default=2500)
    ap.add_argument("--zh", action="store_true", help="use the Chinese prompt template (best for zh source)")
    ap.add_argument("--terms", help="glossary 'src=tgt,src2=tgt2'")
    ap.add_argument("--style", help="target style, e.g. 'formal business letter'")
    ap.add_argument("--json", action="store_true", help="structured-data mode (keys/placeholders kept)")
    ap.add_argument("--context", help="background information to consider")
    args = ap.parse_args()

    src = open(args.file, encoding="utf-8").read() if args.file else (args.text or sys.stdin.read())
    kind, kw = "default", {}
    if args.json:
        kind, kw = "structured", {"fmt": "JSON"}
    elif args.terms:
        kind, kw = "terms", {"terms": dict(x.split("=", 1) for x in args.terms.split(","))}
    elif args.style:
        kind, kw = "style", {"style": args.style}
    elif args.context:
        kind, kw = "context", {"background": args.context}

    parts = [src] if args.json else chunks(src, args.chunk_chars)

    def one(p: str) -> str:
        r = chat(build_prompt(p, args.target, kind, zh=args.zh, **kw))
        if r.error:
            raise SystemExit(f"error: {r.error}")
        if r.finish_reason != "stop":
            print(f"warning: finish_reason={r.finish_reason} for a chunk", file=sys.stderr)
        return r.text.strip()

    with ThreadPoolExecutor(max(1, min(args.jobs, len(parts)))) as ex:
        out = "\n\n".join(ex.map(one, parts))
    if args.out:
        open(args.out, "w", encoding="utf-8").write(out + "\n")
        print(f"wrote {args.out} ({len(parts)} chunks)", file=sys.stderr)
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
