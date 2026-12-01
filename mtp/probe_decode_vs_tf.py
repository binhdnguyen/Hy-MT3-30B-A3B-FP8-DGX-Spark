#!/usr/bin/env python3
"""Does vLLM's MTP layer produce the same output during DECODE (reading its KV cache) as in a
single teacher-forced prefill over the same tokens? Greedy, k=1, one request, in-process."""
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import vllm.model_executor.models.hy_v3_mtp as hmtp  # noqa: E402

REC = []
_mf = hmtp.HYV3MultiTokenPredictorLayer.forward


def mf(self, input_ids, positions, previous_hidden_states, inputs_embeds=None, spec_step_index=0):
    pos = positions.detach().cpu().clone()
    ids = None if input_ids is None else input_ids.detach().cpu().clone()
    ph = previous_hidden_states.detach().float().cpu().clone()
    out = _mf(self, input_ids, positions, previous_hidden_states, inputs_embeds, spec_step_index)
    REC.append((ids, pos, out.detach().float().cpu().clone(), ph))
    return out


hmtp.HYV3MultiTokenPredictorLayer.forward = mf
DRAFT = []   # (positions of the last MTP call, which row was projected, its argmax)
_cl = hmtp.HYV3MTP.compute_logits


def cl(self, hidden_states, *a, **k):
    logits = _cl(self, hidden_states, *a, **k)
    if REC:
        _ids, pos, out, _ph = REC[-1]
        rows = []
        for h in hidden_states.detach().float().cpu():
            d = (out - h[None]).abs().amax(-1)
            rows.append(int(d.argmin()) if float(d.min()) < 1e-2 else -1)
        DRAFT.append((pos.tolist(), rows, logits.argmax(-1).tolist()))
    return logits


hmtp.HYV3MTP.compute_logits = cl
from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(model=sys.argv[1], speculative_config={"method": "mtp", "num_speculative_tokens": 1},
          enforce_eager=True, max_model_len=4096, gpu_memory_utilization=0.40,
          enable_prefix_caching=False, max_num_seqs=1)
tok = llm.get_tokenizer()
prompt = ("Translate the following text into Vietnamese. Note that you should only output the translated "
          "result without any additional explanation:\n\nThe quarterly report shows that revenue from the "
          "Southeast Asian market grew by 18 percent, driven mainly by new distribution agreements in Vietnam "
          "and Thailand. However, rising logistics costs reduced the operating margin by two points.")
ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
REC.clear()
gen = list(llm.generate({"prompt_token_ids": ids}, SamplingParams(temperature=0, max_tokens=60))[0].outputs[0].token_ids)
decode = {}
calls = []
for rid, rpos, rout, rph in REC:
    if rpos.numel() < len(ids) - 1:          # decode-time calls (not the prompt prefill)
        calls.append(rpos.tolist())
        for j in range(rpos.numel()):
            decode[int(rpos[j])] = (int(rid[j]), rout[j], rph[j])
full = ids + gen
dec_rounds = [d for d in DRAFT if len(d[0]) <= 4][:60]
hits = 0
for pos, rows, toks in dec_rounds:
    r = rows[0]
    if r >= 0:
        p = pos[r]
        hits += int(p + 2 < len(full) and toks[0] == full[p + 2])
print("draft rounds (call positions, projected row index, draft token, next-next token):",
      [(pos, rows, toks, full[pos[rows[0]] + 2] if rows[0] >= 0 and pos[rows[0]] + 2 < len(full) else None) for pos, rows, toks in dec_rounds[:14]])
print(f"drafts matching the greedy continuation: {hits}/{len(dec_rounds)}")
# teacher-forced: the whole sequence as a prompt, one forward
REC.clear()
llm.generate({"prompt_token_ids": ids + gen}, SamplingParams(temperature=0, max_tokens=1))
tf = {}
for rid, rpos, rout, rph in REC:
    if rpos.numel() >= len(ids):
        for j in range(rpos.numel()):
            tf[int(rpos[j])] = (int(rid[j]), rout[j], rph[j])
common = sorted(p for p in decode if p in tf and decode[p][0] == tf[p][0])
cos = torch.stack([F.cosine_similarity(decode[p][1], tf[p][1], 0) for p in common])
print(f"prompt {len(ids)} gen {len(gen)}; decode positions {len(decode)}, comparable {len(common)}")
print(f"MTP output decode vs teacher-forced (same token, same position): cos mean {cos.mean():.4f} min {cos.min():.4f}")
cin = torch.stack([F.cosine_similarity(decode[p][2], tf[p][2], 0) for p in common])
print(f"MTP INPUT hidden decode vs teacher-forced: cos mean {cin.mean():.4f} min {cin.min():.4f}")
print("decode MTP calls (positions per call), first 15:", calls[:15])
print("per position (pos, in_cos, out_cos):", [(p, round(float(a), 3), round(float(b), 3)) for p, a, b in zip(common, cin.tolist(), cos.tolist())][:24])
