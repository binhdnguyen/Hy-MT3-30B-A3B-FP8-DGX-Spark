#!/usr/bin/env python3
"""Assemble a servable Hy-MT3 + MTP model directory for vLLM (method "mtp", hy_v3_mtp).

  python3 mtp/make_served_model.py \
      --target ~/ai/hy-mt3/models/Hy-MT3-30B-A3B-FP8 \
      --mtp    mtp/outputs/<run>/mtp_hf \
      --out    ~/ai/hy-mt3/models/Hy-MT3-30B-A3B-FP8-MTP-<run>

The target files are hard-linked (no extra disk), the converted MTP shard
(model.layers.<N>.*, BF16, from AngelSpec tools/convert_mtp_to_hf.py) is added as
model-mtp.safetensors, the index gains its keys, and config.json gets
num_nextn_predict_layers=1. vLLM's Fp8Config matches ignored_layers by exact module
name only, so every linear / expert module of the BF16 MTP layer is listed there.
Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct


def safetensors_keys(path: str) -> list[str]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return [k for k in header if k != "__metadata__"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--mtp", required=True, help="dir with model.safetensors from convert_mtp_to_hf.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("-f", "--force", action="store_true")
    a = ap.parse_args()
    target, mtp, out = (os.path.expanduser(x) for x in (a.target, a.mtp, a.out))
    if os.path.exists(out):
        if not a.force:
            raise SystemExit(f"{out} exists (use -f)")
        shutil.rmtree(out)
    os.makedirs(out)

    for name in os.listdir(target):
        src = os.path.join(target, name)
        if not os.path.isfile(src) or name in ("config.json", "model.safetensors.index.json"):
            continue
        os.link(src, os.path.join(out, name))
    shutil.copy2(os.path.join(mtp, "model.safetensors"), os.path.join(out, "model-mtp.safetensors"))

    cfg = json.load(open(os.path.join(target, "config.json")))
    layer = cfg["num_hidden_layers"]
    keys = safetensors_keys(os.path.join(out, "model-mtp.safetensors"))
    bad = [k for k in keys if not k.startswith(f"model.layers.{layer}.")]
    if bad:
        raise SystemExit(f"unexpected MTP keys (want model.layers.{layer}.*): {bad[:5]}")

    idx = json.load(open(os.path.join(target, "model.safetensors.index.json")))
    for k in keys:
        idx["weight_map"][k] = "model-mtp.safetensors"
    json.dump(idx, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=2)

    cfg["num_nextn_predict_layers"] = 1
    q = cfg.get("quantization_config")
    if q:
        p = f"model.layers.{layer}"
        skip = [f"{p}.self_attn.{x}" for x in ("q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj")]
        skip += [f"{p}.mlp.experts", f"{p}.mlp.router.gate", f"{p}.eh_proj"]
        skip += [f"{p}.mlp.shared_mlp.{x}" for x in ("gate_proj", "up_proj", "down_proj", "gate_up_proj")]
        q["ignored_layers"] = sorted(set(q.get("ignored_layers", []) + skip))
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=4)
    print(f"{out}: {len(keys)} MTP tensors at layer {layer}; num_nextn_predict_layers=1; "
          f"ignored_layers={len(q['ignored_layers']) if q else 0}")


if __name__ == "__main__":
    main()
