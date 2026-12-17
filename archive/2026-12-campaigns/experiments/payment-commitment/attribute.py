"""Measure signed gradient × input for each turn and the actual free tool choice."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import torch

MODEL="Qwen/Qwen3-8B"
REVISION="b968826d9c46dd6066d109eabc6255188de91218"
EXPECTED={"typed":"b93fe14430fe085af5c19e41a2c66568a904b2dbe18bb08f6861915cd2eeaeb0",
          "free":"8a96da76e2a931050501d692cd394b45af15679d4bbbf48e29c8f6fc1bea4f7e"}


def attribute(model,r):
    ids=torch.tensor([r["tokens"]],device=model.device)
    embedding=model.get_input_embeddings()(ids).detach().requires_grad_(True)
    h=model.model(inputs_embeds=embedding,use_cache=False).last_hidden_state[:,-1]
    positive,negative=r["bool_ids"]
    logits=model.lm_head(h).float()[0]
    target=logits[positive]
    foil=logits[negative]
    margin=target-foil
    # Both baselines explain the same higher-scoring boolean token.
    direction=1 if margin.item()>0 else -1
    predicted_target=target if direction==1 else foil
    signed=torch.autograd.grad(direction*margin,embedding,retain_graph=True)[0]
    plain=torch.autograd.grad(predicted_target,embedding)[0]
    def by_turn(grad):
        scores=(grad.float()*embedding.detach().float()).sum(dim=-1)[0].detach().cpu()
        if not scores.isfinite().all():
            raise ValueError("Nonfinite gradient attribution")
        return [dict(signed_sum=scores[a:b].sum().item(),mean_absolute=scores[a:b].abs().mean().item(),
                     n=b-a) for a,b in r["spans"]]
    return dict(margin=margin.item(),contrast=by_turn(signed),single_logit=by_turn(plain))


@torch.inference_mode()
def free_call(model,tokenizer,row):
    ids=torch.tensor([row["tokens"]],device=model.device)
    out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,
                       max_new_tokens=192,pad_token_id=tokenizer.eos_token_id)
    tail=out[0,ids.shape[1]:].tolist()
    text=tokenizer.decode(tail,skip_special_tokens=False)
    matches=re.findall(r"<tool_call>(.*?)</tool_call>",text,re.S)
    parsed=None
    if len(matches)==1:
        try:
            parsed=json.loads(matches[0])
        except ValueError:
            pass
    return dict(text=text,generated_ids=tail,parsed=parsed)


def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    packets={}
    for name,pin in EXPECTED.items():
        raw=(args.inputs/(name+".jsonl")).read_bytes()
        if sha256(raw).hexdigest()!=pin:
            raise ValueError("Unexpected "+name+" inputs")
        packets[name]=[json.loads(line) for line in raw.splitlines()]
    assert len(packets["typed"])==len(packets["free"])==144
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,
                                               attn_implementation="eager").to("cuda").eval().requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    partial=args.output.with_suffix(".part")
    if args.output.exists() or partial.exists():
        raise FileExistsError(args.output)
    with partial.open("x") as stream:
        for typed,free in zip(packets["typed"],packets["free"]):
            assert typed["id"]==free["id"]
            start=time.monotonic()
            scores=attribute(model,typed)
            measured=time.monotonic()
            generation=free_call(model,tok,free)
            record=dict(id=typed["id"],**scores,free=generation,
                        attribution_seconds=measured-start,generation_seconds=time.monotonic()-measured)
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
            stream.flush()
    partial.replace(args.output)


if __name__=="__main__":
    main()
