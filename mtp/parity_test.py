#!/usr/bin/env python3
"""Numerical parity: AngelSpec MTPDraftModel (trained DCP checkpoint) vs a plain-PyTorch
re-implementation of vLLM 0.34 ``hy_v3_mtp`` (HYV3MultiTokenPredictorLayer.forward) fed
from the exported HF shard. Same inputs, fp32, one forward (spec step 0).

Run inside angelspec-hymt3 with --gpus:
  python3 /work/parity_test.py --ckpt /work/outputs/<run>/checkpoints/iter_XXXXXXX \
      --hf /work/outputs/<run>/mtp_hf --target /models/Hy-MT3-30B-A3B-FP8
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

sys.path.insert(0, "/opt/AngelSpec/tools")


def target_tensor(target, key):
    idx = json.load(open(os.path.join(target, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(target, idx[key]), framework="pt") as f:
        return f.get_tensor(key)


def rms(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * w.float()


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def reference(W, P, E, H, pos, cfg):
    eps = cfg["rms_norm_eps"]
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    T = E.shape[0]
    E = E.clone()
    E[pos == 0] = 0
    x = torch.cat([rms(E, W[P + "enorm.weight"], eps), rms(H, W[P + "hnorm.weight"], eps)], -1)
    x = x @ W[P + "eh_proj.weight"].float().T
    res = x
    y = rms(x, W[P + "input_layernorm.weight"], eps)
    q = (y @ W[P + "self_attn.q_proj.weight"].float().T).view(T, nh, hd)
    k = (y @ W[P + "self_attn.k_proj.weight"].float().T).view(T, nkv, hd)
    v = (y @ W[P + "self_attn.v_proj.weight"].float().T).view(T, nkv, hd)
    q = rms(q, W[P + "self_attn.q_norm.weight"], eps)
    k = rms(k, W[P + "self_attn.k_norm.weight"], eps)
    inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, hd, 2, device=E.device).float() / hd))
    fr = pos.float()[:, None] * inv[None]
    emb = torch.cat([fr, fr], -1)
    cos, sin = emb.cos()[:, None], emb.sin()[:, None]
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    g = nh // nkv
    k = k.repeat_interleave(g, 1)
    v = v.repeat_interleave(g, 1)
    s = torch.einsum("thd,shd->hts", q, k) / math.sqrt(hd)
    s = s + torch.full((T, T), float("-inf"), device=E.device).triu(1)
    a = torch.einsum("hts,shd->thd", s.softmax(-1), v).reshape(T, nh * hd)
    h2 = res + a @ W[P + "self_attn.o_proj.weight"].float().T
    z = rms(h2, W[P + "post_attention_layernorm.weight"], eps)
    sc = (z @ W[P + "mlp.router.gate.weight"].float().T).sigmoid()
    idx = (sc + W[P + "mlp.expert_bias"].float()).topk(cfg["num_experts_per_tok"], -1).indices
    wt = sc.gather(1, idx)
    if cfg.get("route_norm", True):
        wt = wt / wt.sum(-1, keepdim=True)
    wt = wt * cfg["router_scaling_factor"]
    routed = torch.zeros_like(z)
    for t in range(T):
        for j in range(idx.shape[1]):
            e = int(idx[t, j])
            gp = W[f"{P}mlp.experts.{e}.gate_proj.weight"].float()
            up = W[f"{P}mlp.experts.{e}.up_proj.weight"].float()
            dn = W[f"{P}mlp.experts.{e}.down_proj.weight"].float()
            routed[t] += wt[t, j] * (dn @ (F.silu(gp @ z[t]) * (up @ z[t])))
    sh = W[P + "mlp.shared_mlp.down_proj.weight"].float() @ (
        F.silu(W[P + "mlp.shared_mlp.gate_proj.weight"].float() @ z.T)
        * (W[P + "mlp.shared_mlp.up_proj.weight"].float() @ z.T))
    out = h2 + routed + sh.T
    return rms(out, W[P + "final_layernorm.weight"], eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft-config", default="/work/configs/mtp_hymt3_draft_config.json")
    ap.add_argument("--tokens", type=int, default=64)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    cfgd = json.load(open(a.draft_config))

    from angelspec.models.draft.mtp import MTPConfig, MTPDraftModel
    from angelspec.training.mtp_rope import configure_mtp_rope
    from convert_mtp_to_hf import _detect_model_dir, _load_dcp_state_dict, _strip_to_draft

    cfg = configure_mtp_rope(MTPConfig(**cfgd), a.target)
    m = MTPDraftModel(cfg, attention_backend="sdpa")
    sd = _strip_to_draft(_load_dcp_state_dict(_detect_model_dir(a.ckpt)))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print("A load: missing", [k for k in missing if not k.startswith(("embed_tokens", "lm_head"))],
          "unexpected", unexpected)
    m = m.to(dev).float().eval()

    emb = target_tensor(a.target, "model.embed_tokens.weight").to(dev)
    lm = target_tensor(a.target, "lm_head.weight").to(dev).float()
    T = a.tokens
    ids = torch.randint(0, 120000, (T,), device=dev)
    E = emb[ids].float()
    H = torch.randn(T, cfgd["hidden_size"], device=dev)
    pos = torch.arange(T, device=dev)

    with torch.no_grad():
        outA, _, _ = m.backbone(input_embeds=E[None], hidden_states=H[None], attention_mask=None,
                                position_ids=pos[None], use_cache=False)
        outA = outA[0].float()
        W = {k: v.to(dev) for k, v in load_file(os.path.join(a.hf, "model.safetensors")).items()}
        P = "model.layers.48."
        rc = {**cfgd}
        outB = reference(W, P, E, H, pos, rc)

    cos = F.cosine_similarity(outA, outB, dim=-1)
    aa, ab = (outA @ lm.T).argmax(-1), (outB @ lm.T).argmax(-1)
    print(f"final hidden: cos min {cos.min():.6f} mean {cos.mean():.6f}; max|diff| {(outA - outB).abs().max():.4e}")
    print(f"argmax agreement A vs B: {(aa == ab).float().mean():.3f}")
    # localize: compare the eh_proj input fusion alone
    with torch.no_grad():
        E0 = E.clone(); E0[0] = 0
        xA = m.eh_proj(torch.cat([m.enorm(E0[None]), m.hnorm(H[None])], -1))[0].float()
        eps = cfgd["rms_norm_eps"]
        xB = torch.cat([rms(E0, W[P + "enorm.weight"], eps), rms(H, W[P + "hnorm.weight"], eps)], -1) @ W[P + "eh_proj.weight"].float().T
        print(f"eh_proj stage: cos mean {F.cosine_similarity(xA, xB, dim=-1).mean():.6f}")


if __name__ == "__main__":
    main()
