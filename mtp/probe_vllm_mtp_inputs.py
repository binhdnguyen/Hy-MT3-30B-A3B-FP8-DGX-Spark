#!/usr/bin/env python3
"""Record what vLLM 0.34 feeds the hy_v3 MTP layer vs. what the target produced.
Runs the engine in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0) and monkeypatches:
  HYV3Model.forward                      -> target positions + returned hidden
  HYV3MultiTokenPredictorLayer.forward   -> MTP input_ids, positions, previous_hidden_states
Then checks the training convention: at index j the MTP gets embed(token[j+1]) and the
target's hidden at j (post final norm)."""
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import vllm.model_executor.models.hy_v3 as hv3  # noqa: E402
import vllm.model_executor.models.hy_v3_mtp as hmtp  # noqa: E402

REC = {"target": [], "mtp": []}
_tf = hv3.HYV3Model.forward
_mf = hmtp.HYV3MultiTokenPredictorLayer.forward


def tf(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kw):
    out = _tf(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kw)
    h = out[0] if isinstance(out, tuple) else out
    REC["target"].append((None if input_ids is None else input_ids.detach().cpu().clone(),
                          positions.detach().cpu().clone(), h.detach().float().cpu().clone()))
    return out


def mf(self, input_ids, positions, previous_hidden_states, inputs_embeds=None, spec_step_index=0):
    rec = [None if input_ids is None else input_ids.detach().cpu().clone(),
           positions.detach().cpu().clone(),
           previous_hidden_states.detach().float().cpu().clone(), spec_step_index]
    # inputs_embeds is modified in place by the layer (position-0 masking): copy first
    emb_in = None if inputs_embeds is None else inputs_embeds.detach().float().cpu().clone()
    out = _mf(self, input_ids, positions, previous_hidden_states, inputs_embeds, spec_step_index)
    REC["mtp"].append(tuple(rec + [emb_in, out.detach().float().cpu().clone()]))
    return out


hv3.HYV3Model.forward = tf
hmtp.HYV3MultiTokenPredictorLayer.forward = mf

from vllm import LLM, SamplingParams  # noqa: E402

model = sys.argv[1]
llm = LLM(model=model, speculative_config={"method": "mtp", "num_speculative_tokens": 1},
          enforce_eager=True, max_model_len=8192, gpu_memory_utilization=0.40,
          enable_prefix_caching=False, max_num_seqs=1)
tok = llm.get_tokenizer()
prompt = ("Translate the following text into Vietnamese. Note that you should only output the "
          "translated result without any additional explanation:\n\nThe shipment was delayed by heavy "
          "rain, but the customer agreed to accept partial delivery on Friday.")
import json as _json
if len(sys.argv) > 2:   # teacher-forced: a full conversation (prompt + model's own answer) as the prompt
    _conv = [_json.loads(l) for l in open(sys.argv[2])][int(sys.argv[3]) if len(sys.argv) > 3 else 0]["conversations"]
    ids = tok.apply_chat_template(_conv, tokenize=True)
    _gen = tok.apply_chat_template(_conv[:-1], tokenize=True, add_generation_prompt=True)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    _gen = _gen["input_ids"] if hasattr(_gen, "keys") else _gen
    ANSWER_START = len(_gen)
else:
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    ANSWER_START = len(ids)
REC["target"].clear(); REC["mtp"].clear()
out = llm.generate({"prompt_token_ids": ids}, SamplingParams(temperature=0, max_tokens=1 if len(sys.argv) > 2 else 12))
gen = out[0].outputs[0].token_ids
print("prompt len", len(ids), "generated", gen)
print("#target calls", len(REC["target"]), "#mtp calls", len(REC["mtp"]))
# prefill: first target call with the whole prompt, first mtp call after it
t_ids, t_pos, t_h = next((r for r in REC["target"] if r[1].numel() >= len(ids)), REC["target"][0])
m_ids, m_pos, m_h, step, m_emb, m_out = next((r for r in REC["mtp"] if r[1].numel() >= len(ids) - 1), REC["mtp"][0])
print("target prefill positions", t_pos[:4].tolist(), "...", t_pos[-2:].tolist(), "n", t_pos.numel())
print("mtp prefill positions   ", m_pos[:4].tolist(), "...", m_pos[-2:].tolist(), "n", m_pos.numel(), "step", step)
full = list(ids) + list(gen)
n = min(m_pos.numel(), t_pos.numel())
if m_ids is not None:
    shift_ok = sum(int(m_ids[j]) == full[int(m_pos[j]) + 1] for j in range(n)) / n
    same_ok = sum(int(m_ids[j]) == full[int(m_pos[j])] for j in range(n)) / n
    print(f"mtp input_ids == token[pos+1]: {shift_ok:.3f}   == token[pos]: {same_ok:.3f}")
tmap = {int(p): t_h[i] for i, p in enumerate(t_pos)}
cos_same = torch.stack([F.cosine_similarity(m_h[j], tmap[int(m_pos[j])], 0) for j in range(n) if int(m_pos[j]) in tmap])
cos_prev = torch.stack([F.cosine_similarity(m_h[j], tmap[int(m_pos[j]) - 1], 0) for j in range(n) if int(m_pos[j]) - 1 in tmap])
print(f"mtp prev_hidden vs target hidden at SAME position: cos mean {cos_same.mean():.4f}")
print(f"mtp prev_hidden vs target hidden at position-1:    cos mean {cos_prev.mean():.4f}")
print("norms: mtp prev_hidden", m_h.norm(dim=-1).mean().item(), "target hidden", t_h.norm(dim=-1).mean().item())

torch.save({"answer_start": ANSWER_START, "target_hidden": t_h, "target_pos": t_pos, "ids": m_ids, "pos": m_pos, "prev_hidden": m_h, "inputs_embeds": m_emb, "out": m_out,
            "prompt_ids": list(ids)}, "/work/probe_prefill.pt")
print("saved /work/probe_prefill.pt", m_out.shape)
