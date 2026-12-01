#!/usr/bin/env python3
"""Run AngelSpec's MTPDraftModel (trained DCP checkpoint) on the exact inputs vLLM fed its
MTP layer (mtp/probe_vllm_mtp_inputs.py -> probe_prefill.pt) and compare with vLLM's output."""
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/opt/AngelSpec/tools")
from angelspec.models.draft.mtp import MTPConfig, MTPDraftModel  # noqa: E402
from angelspec.training.mtp_rope import configure_mtp_rope  # noqa: E402
from convert_mtp_to_hf import _detect_model_dir, _load_dcp_state_dict, _strip_to_draft  # noqa: E402

ckpt, target = sys.argv[1], sys.argv[2]
d = torch.load("/work/probe_prefill.pt")
cfg = configure_mtp_rope(MTPConfig(**json.load(open("/work/configs/mtp_hymt3_draft_config.json"))), target)
for dtype in (torch.float32, torch.bfloat16):
    m = MTPDraftModel(cfg, attention_backend="sdpa")
    m.load_state_dict(_strip_to_draft(_load_dcp_state_dict(_detect_model_dir(ckpt))), strict=False)
    m = m.to("cuda", dtype).eval()
    E = d["inputs_embeds"].to("cuda", dtype)
    H = d["prev_hidden"].to("cuda", dtype)
    pos = d["pos"].to("cuda")
    with torch.no_grad():
        out, _, _ = m.backbone(input_embeds=E[None], hidden_states=H[None], attention_mask=None,
                               position_ids=pos[None], use_cache=False)
    a, b = out[0].float().cpu(), d["out"]
    cos = F.cosine_similarity(a, b, dim=-1)
    print(f"{dtype}: AngelSpec vs vLLM MTP output cos mean {cos.mean():.4f} min {cos.min():.4f}; "
          f"|a| {a.norm(dim=-1).mean():.2f} |b| {b.norm(dim=-1).mean():.2f}")
    print("  per-position cos (first 12):", [round(x, 3) for x in cos[:12].tolist()])
