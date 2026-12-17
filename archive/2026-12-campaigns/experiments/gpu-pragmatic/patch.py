"""Exploratory paired residual-stream intervention at the final prompt token."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiment import MODEL, REVISION, prompt

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=MODEL)
parser.add_argument("--revision", default=REVISION)
parser.add_argument("--out", type=Path, default=Path("patch-result.json"))
args = parser.parse_args()
rows = sorted([json.loads(l) for l in Path("blind.jsonl").read_text().splitlines()], key=lambda r: (r["pair"],r["hold"]))
tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.float16).cuda().eval()
layer = model.config.num_hidden_layers // 2
ab = [tokenizer.encode(c,add_special_tokens=False)[0] for c in "AB"]
report = {}
for swap in (False, True):
    prompts = [tokenizer.apply_chat_template(prompt(row,swap), tokenize=False, add_generation_prompt=True) for row in rows]
    acts = []
    def evaluate(donors):
        margins = []
        for j in range(0,len(rows),6):
            inputs = tokenizer(prompts[j:j+6], padding=True, return_tensors="pt").to("cuda")
            def patch(module, args):
                features = args[0].clone()
                features[:,-1] = torch.stack([acts[i] for i in donors[j:j+len(features)]])
                return (features, *args[1:])
            hook = model.model.layers[layer].register_forward_pre_hook(patch) if donors is not None else None
            try:
                with torch.inference_mode():
                    out = model(**inputs, use_cache=False, output_hidden_states=donors is None)
                if donors is None:
                    acts.extend(out.hidden_states[layer][:,-1].detach().clone())
                logits = out.logits[:,-1,ab].float()
                margins.extend(((logits[:,1]-logits[:,0]) * (-1 if swap else 1)).tolist())
            finally:
                if hook:
                    hook.remove()
        return np.array(margins)
    base = evaluate(None)
    indices = np.arange(len(rows))
    effects = {}
    same_action = []
    for i, row in enumerate(rows):
        donors = [j for j, r in enumerate(rows) if j != i and r["action"] == row["action"] and r["hold"] == row["hold"]]
        same_action.append(next((j for j in donors if j > i), donors[0]))
    for name, donors in [("same_label_same_action", same_action), ("paired_opposite", indices^1), ("same_label_next_pair", (indices+2)%len(rows)), ("self",indices)]:
        margins=evaluate(donors)
        # Positive effect moves the output towards the opposite gold state.
        aligned=(margins-base)*np.array([1-2*r["hold"] for r in rows])
        effects[name]={"mean_toward_opposite":float(aligned.mean()), "n_positive":int((aligned>0).sum()),
                       "changed_decisions":int(((base>0)!=(margins>0)).sum()),"margins":margins.tolist()}
    report[str(swap)]={"baseline":base.tolist(),"effects":effects}
args.out.write_text(json.dumps({"model":args.model, "revision":args.revision, "layer":layer, "ordered_ids":[[r["pair"],r["hold"]] for r in rows], "results":report},indent=2)+"\n")
