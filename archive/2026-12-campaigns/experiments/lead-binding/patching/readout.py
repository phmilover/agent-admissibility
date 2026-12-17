"""Audit whether the binary margin agrees with the model's unconstrained first token."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from run import MODEL,REVISION


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("inputs",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--weights",default=MODEL);a=p.parse_args()
    freeze=json.loads((a.inputs/"freeze.json").read_bytes());data=(a.inputs/"pairs.jsonl").read_bytes()
    assert sha256(data).hexdigest()==freeze["sha256"]
    tok=AutoTokenizer.from_pretrained(a.weights,revision=REVISION)
    model=AutoModelForCausalLM.from_pretrained(a.weights,revision=REVISION,torch_dtype=torch.bfloat16,
                     attn_implementation="eager").to("cuda").eval()
    labels=[freeze["labels"][c][0] for c in "AB"]
    outputs=[]
    for row in map(json.loads,data.splitlines()):
        ids=torch.tensor([r["input_ids"] for r in row["pair"]],device=model.device)
        scores=model.lm_head(model.model(input_ids=ids,use_cache=False).last_hidden_state[:,-1]).float()
        mass=scores.softmax(-1)[:,labels].sum(-1).tolist()
        winners=scores.argmax(-1).tolist()
        for i,r in enumerate(row["pair"]):
            outputs.append(dict(family=row["family"],split=row["split"],mirror=row["mirror"],
              reverse_choices=row["reverse_choices"],side=i,correct=r["correct"],top_id=winners[i],
              top_text=tok.decode([winners[i]]),valid_label=winners[i] in labels,
              top_correct=winners[i]==labels["AB".index(r["correct"])],mass_ab=mass[i],
              margin_ab=(scores[i,labels[0]]-scores[i,labels[1]]).item()))
    assert len(outputs)==2*freeze["pairs"]
    partial=a.out/"readout.part";partial.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in outputs))
    partial.replace(a.out/"readout.jsonl")


if __name__=="__main__":
    main()
