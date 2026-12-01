#!/usr/bin/env python3
"""Make tencent/Hy-MT3-1.8B(-FP8) usable as a vLLM draft model for Hy-MT3-30B-A3B.

The 1.8B and the 30B share the tokenizer: all 120,000 base ids and the BPE merges are
identical, only 13 special tokens differ. vLLM's draft_model method requires an equal
vocab_size (1.8B: 120818, 30B: 120832), so every vocab-sized tensor (the tied
embed_tokens) is padded with zero rows and config.json gets the target's vocab_size.
The source directory is left untouched.

  python3 pad_draft_vocab.py <src_dir> <dst_dir> [target_vocab=120832]
Needs torch + safetensors (run it inside the vLLM image, see download.sh draft).
"""
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

src, dst = sys.argv[1], sys.argv[2]
V = int(sys.argv[3]) if len(sys.argv) > 3 else 120832
os.makedirs(dst, exist_ok=True)
cfg = json.load(open(os.path.join(src, "config.json")))
old = cfg["vocab_size"]
if old > V:
    raise SystemExit(f"draft vocab {old} > target vocab {V}")
idx_path = os.path.join(src, "model.safetensors.index.json")
files = (sorted(set(json.load(open(idx_path))["weight_map"].values()))
         if os.path.exists(idx_path) else ["model.safetensors"])
for f in os.listdir(src):
    p = os.path.join(src, f)
    if os.path.isfile(p) and not f.endswith(".safetensors") and f != "config.json":
        shutil.copy2(p, os.path.join(dst, f))
for f in files:
    t = load_file(os.path.join(src, f))
    for k, v in list(t.items()):
        if v.dim() == 2 and v.shape[0] == old and old != V:
            t[k] = torch.cat([v, v.new_zeros((V - old, v.shape[1]))], 0).contiguous()
            print(f"{f}: {k} {tuple(v.shape)} -> {tuple(t[k].shape)}")
    save_file(t, os.path.join(dst, f), metadata={"format": "pt"})
cfg["vocab_size"] = V
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
print(f"{dst}: vocab_size {old} -> {V}")
