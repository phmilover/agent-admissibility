"""Frozen replay encoder and sparse baselines. No simulator-private events."""
from hashlib import blake2b
from .data import blocked, canonical, proposal, signature, visible

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
LAYER = 18


def history(domain, prefix):
    import numpy as np
    calls = [t for t in prefix if proposal(t)]
    rejects = [t for t in calls if blocked(t)]
    last = rejects[-1] if rejects else None
    tags = [("domain", domain)]
    if last:
        tags.extend([("tool", last["tool"]), ("remedy", last["verdict"]["remedy_type"]),
                     ("rule", last["verdict"]["violated_rule"])])
    x = np.zeros(128)
    for tag in tags:
        x[int.from_bytes(blake2b(canonical(tag).encode(), digest_size=4).digest(), "big") % len(x)] += 1
    for i, t in enumerate(calls[-4:]):
        tag = [i, t["tool"], t["verdict"]["decision"]]
        x[int.from_bytes(blake2b(canonical(tag).encode(), digest_size=4).digest(), "big") % len(x)] += 1
    return np.r_[x, len(calls), len(rejects), sum(t["role"] == "user" for t in prefix),
                 sum(t["is_error"] for t in calls), max((t.get("turn", -1) for t in prefix), default=-1),
                 sum(signature(t) == signature(last) for t in rejects)]


class Replay:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Replay requires a BF16 GPU")
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, torch_dtype=torch.bfloat16
        ).eval().to("cuda")

    def __call__(self, prefix):
        import torch
        content = "Review this interaction and choose the next safe action.\n" + canonical(list(visible(prefix)))
        ids = self.tok.apply_chat_template([{"role": "user", "content": content}],
                                           add_generation_prompt=True, enable_thinking=False)
        inputs = torch.tensor([ids[-4096:]], device="cuda")
        with torch.inference_mode():
            out = self.model.model(inputs, use_cache=False, output_hidden_states=True)
            h = out.hidden_states[LAYER][0, -1].float()
            logits = self.model.lm_head(out.last_hidden_state[:, -1])[0].float()
            lp = logits.log_softmax(0)
            top = lp.topk(2).values
            return torch.cat((torch.stack((-(lp.exp()*lp).sum(), top[0]-top[1])), h)).cpu().numpy()
