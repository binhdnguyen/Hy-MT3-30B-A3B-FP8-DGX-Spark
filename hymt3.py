"""Shared client helpers for the Hy-MT3 recipe (stdlib only).

Prompt templates are copied from the Hy-MT3 model card. The model has no
default system prompt and expects the whole instruction in one user turn.
Language names: English names in English prompts, Chinese names in Chinese
prompts.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.parse
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config() -> dict:
    """config.env, then local.env, then the process environment (highest)."""
    cfg: dict[str, str] = {}
    for name in ("config.env", "local.env"):
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip().strip('"').strip("'")
    for k in list(cfg):
        if k in os.environ:
            cfg[k] = os.environ[k]
    return cfg


CFG = load_config()
BASE_URL = os.environ.get("HYMT3_URL", f"http://127.0.0.1:{CFG.get('PORT', '8890')}")
MODEL = os.environ.get("HYMT3_MODEL", CFG.get("SERVED_NAME", "hy-mt3-30b-a3b"))

SAMPLING = {
    "temperature": float(CFG.get("TEMPERATURE", 0.7)),
    "top_p": float(CFG.get("TOP_P", 1.0)),
    "top_k": int(CFG.get("TOP_K", -1)),
    "repetition_penalty": float(CFG.get("REPETITION_PENALTY", 1.0)),
}

# ---------------------------------------------------------------- prompts ---
EN = {
    "default": "Translate the following text into {target}. Note that you should only output "
               "the translated result without any additional explanation:\n\n{text}",
    "terms": "Reference the following translations:\n{terms}\nTranslate the following text into "
             "{target}. Note that you must ONLY output the translated result without any "
             "additional explanation:\n\n{text}",
    "style": "Please translate the following text into {target}. Note that the translation style "
             "must strictly conform to [{style}]:\n\n{text}",
    "delimiters": "Please accurately translate the following text into {target}. You must retain the "
                  "exact same number of delimiters in the translation. Strictly do not omit, escape, "
                  "or translate these symbols, and pay close attention to their placement.\n\n{text}",
    "structured": "### Task\nTranslate the user-facing text within the following {fmt} data into "
                  "{target}.\n### Strict Rules\n1. Structure Preservation: You MUST preserve the "
                  "original {fmt} data structure, nesting, hierarchy, and indentation exactly as they "
                  "are.\n2. Selective Translation: Translate ONLY the visible, user-facing text "
                  "content/values.\n3. Strict Non-Translation: NEVER translate or alter code tags, "
                  "keys, properties, object names, or variable placeholders. Leave them exactly in "
                  "their original English/code form.\n### Source Data\n{text}",
    "context": "[Background Information]\n{background}\nPlease translate the following text into "
               "{target}, taking the provided background information into consideration.\n"
               "[Source Text]\n{text}",
}
ZH = {
    "default": "将以下文本翻译为{target}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}",
    "terms": "参考下面的翻译：\n{terms}\n将以下文本翻译为{target}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}",
    "style": "请将以下文本翻译为{target}。\n注意翻译的风格要严格符合【{style}】\n\n{text}",
}
ZH_LANG = {"Vietnamese": "越南语", "English": "英语", "Chinese": "中文", "Japanese": "日语",
           "Korean": "韩语", "Thai": "泰语", "French": "法语", "German": "德语",
           "Traditional Chinese": "繁体中文", "Indonesian": "印尼语", "Russian": "俄语"}


def build_prompt(text: str, target: str, kind: str = "default", *, terms: dict | None = None,
                 style: str = "", fmt: str = "JSON", background: str = "", zh: bool = False) -> str:
    if zh and kind in ZH:
        tpl, tgt = ZH[kind], ZH_LANG.get(target, target)
        term_line = "{} 翻译成 {}"
    else:
        tpl, tgt = EN[kind], target
        term_line = "{} translates to {}"
    term_block = "\n".join(term_line.format(k, v) for k, v in (terms or {}).items())
    return tpl.format(text=text, target=tgt, terms=term_block, style=style, fmt=fmt,
                      background=background)


# ------------------------------------------------------------------- http ---
@dataclass
class Result:
    text: str = ""
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    t_start: float = 0.0
    t_first: float | None = None
    t_end: float = 0.0
    error: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def ttft(self) -> float | None:
        return None if self.t_first is None else self.t_first - self.t_start

    @property
    def decode_tps(self) -> float | None:
        if self.t_first is None or self.completion_tokens < 2 or self.t_end <= self.t_first:
            return None
        return (self.completion_tokens - 1) / (self.t_end - self.t_first)


def _conn(timeout: float = 600):
    u = urllib.parse.urlparse(BASE_URL)
    return http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=timeout)


def get_json(path: str, timeout: float = 10):
    c = _conn(timeout)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read()
    c.close()
    if r.status != 200:
        raise RuntimeError(f"GET {path}: HTTP {r.status} {body[:200]!r}")
    return json.loads(body)


def get_text(path: str, timeout: float = 10) -> str:
    c = _conn(timeout)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read().decode("utf-8", "replace")
    c.close()
    return body


def chat(prompt: str, *, max_tokens: int = int(CFG.get("MAX_TOKENS", 4096)), stream: bool = True,
         timeout: float = 900, **overrides) -> Result:
    """One translation call. Streams so TTFT and decode speed can be measured."""
    msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    body = {"model": MODEL, "messages": msgs,
            "max_tokens": max_tokens, "stream": stream, **SAMPLING, **overrides}
    if stream:
        body["stream_options"] = {"include_usage": True}
    res = Result(t_start=time.perf_counter())
    try:
        c = _conn(timeout)
        c.request("POST", "/v1/chat/completions", body=json.dumps(body),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            res.error = f"HTTP {r.status}: {r.read()[:300]!r}"
            return res
        if not stream:
            d = json.loads(r.read())
            ch = d["choices"][0]
            res.text = ch["message"].get("content") or ""
            res.finish_reason = ch.get("finish_reason")
            res.prompt_tokens = d["usage"]["prompt_tokens"]
            res.completion_tokens = d["usage"]["completion_tokens"]
            res.t_first = res.t_end = time.perf_counter()
            return res
        parts = []
        for raw in r:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            d = json.loads(data)
            if d.get("usage"):
                res.prompt_tokens = d["usage"].get("prompt_tokens", 0)
                res.completion_tokens = d["usage"].get("completion_tokens", 0)
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                piece = delta.get("content") or ""
                if (piece or delta.get("reasoning_content")) and res.t_first is None:
                    res.t_first = time.perf_counter()
                if delta.get("reasoning_content"):
                    res.extra["reasoning"] = res.extra.get("reasoning", "") + delta["reasoning_content"]
                parts.append(piece)
                if ch.get("finish_reason"):
                    res.finish_reason = ch["finish_reason"]
        res.text = "".join(parts)
        c.close()
    except Exception as e:  # noqa: BLE001 - surface any transport error in the result
        res.error = f"{type(e).__name__}: {e}"
    finally:
        res.t_end = time.perf_counter()
    return res


def metric(name: str) -> float:
    """Sum of a Prometheus counter/gauge across label sets from /metrics."""
    total, found = 0.0, False
    for line in get_text("/metrics").splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"([a-zA-Z_:]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if m and m.group(1) == name:
            total += float(m.group(3))
            found = True
    if not found:
        raise KeyError(name)
    return total


CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
