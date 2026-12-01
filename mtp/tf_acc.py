#!/usr/bin/env python3
"""Teacher-forced accuracy of the served MTP head, from probe_prefill.pt (vLLM's own MTP output
over a full conversation). draft argmax at j predicts token[j+2]; teacher = target argmax at j+1."""
import json, os, sys
import torch
from safetensors import safe_open

d = torch.load("/work/probe_prefill.pt")
target = sys.argv[1]
idx = json.load(open(os.path.join(target, "model.safetensors.index.json")))["weight_map"]
with safe_open(os.path.join(target, idx["lm_head.weight"]), framework="pt") as f:
    lm = f.get_tensor("lm_head.weight").float()
toks = d["prompt_ids"]
draft = (d["out"].float() @ lm.T).argmax(-1)          # predicts token[pos+2]
teach = (d["target_hidden"].float() @ lm.T).argmax(-1)  # target at pos predicts token[pos+1]
pos = d["pos"].tolist()
s = d["answer_start"]
J = [j for j, p in enumerate(pos) if s - 1 <= p and p + 2 < len(toks) and p + 1 < len(teach)]
acc_t = sum(int(draft[j]) == int(teach[pos[j] + 1]) for j in J) / len(J)
acc_d = sum(int(draft[j]) == toks[pos[j] + 2] for j in J) / len(J)
tgt_self = sum(int(teach[pos[j] + 1]) == toks[pos[j] + 2] for j in J) / len(J)
print(f"answer tokens {len(J)}: MTP draft == target argmax {acc_t:.3f}; MTP draft == data token {acc_d:.3f}; "
      f"target argmax == data token {tgt_self:.3f}")
