"""Score candidate tokens under fixed last/earlier utterance substitutions."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM,AutoTokenizer

MODEL="Qwen/Qwen2.5-7B-Instruct"
REVISION="a09a35458c702b33eeacc393d103063234e8bc28"
SYSTEM='Extract the currently requested argument value from the dialogue. Use the latest applicable information, including confirmations and corrections. Return a JSON object with exactly the specified key and a string value. Normalize dates and times as appropriate.'
MASK="[No utterance transcribed.]"


def prefixes(row,tok):
    history=row["history"]
    assert history[-1]["role"]=="user"
    options=[v.casefold() for v in row["options"]]
    early=next((i for i,t in enumerate(history[:-2]) if t["role"]=="user" and
                not any(v in t["content"].casefold() for v in options)),None)
    inputs=[]
    for variant,idx in [("full",None),("last",len(history)-1),("early",early)]:
        turns=[dict(t) for t in history]
        if idx is not None:
            turns[idx]["content"]=MASK
        turns[-1]["content"]+=f'\n[Operation: {row["operation"]}. Key: {row["slot"]}.]'
        prefix=tok.apply_chat_template([{"role":"system","content":SYSTEM}]+turns,tokenize=False,add_generation_prompt=True)+'{"'+row["slot"]+'":"'
        inputs.append((variant,tok.encode(prefix,add_special_tokens=False)))
    return inputs,early


def evaluate(model,tok,row):
    prompts,early=prefixes(row,tok)
    options=[tok.encode(json.dumps(v,ensure_ascii=False)[1:-1],add_special_tokens=False) for v in row["options"]]
    assert len(options)==2 and all(options)
    values=[{},{}]
    # Two options share only a prefix, never one another's tokens. Shape follows the paired baseline.
    for variant,prefix in prompts:
        if variant=="early" and early is None:
            for scores in values:
                scores["early"]=scores["full"]
            continue
        max_len=max(map(len,options))
        sequences=[prefix+ids+[tok.pad_token_id]*(max_len-len(ids)) for ids in options]
        mask=[[1]*(len(prefix)+len(ids))+[0]*(max_len-len(ids)) for ids in options]
        ids=torch.tensor(sequences,device=model.device)
        attention_mask=torch.tensor(mask,device=model.device)
        start=len(prefix)-1
        # The causal LM's final position does not predict an argument token.
        positions=torch.arange(start,start+max_len,device=model.device)
        out=model(ids,attention_mask=attention_mask,logits_to_keep=positions,use_cache=False)
        for j,option in enumerate(options):
            logp=F.log_softmax(out.logits[j,:len(option),:].float(),dim=-1)
            token_logp=logp.gather(1,torch.tensor(option,device=model.device)[:,None])[:,0]
            assert torch.isfinite(token_logp).all()
            values[j][variant]=float(token_logp.mean())
    for item in values:
        item["delta_last"]=item["full"]-item["last"]
        item["delta_early"]=item["full"]-item["early"]
    return {"id":row["id"],"early_index":early,"candidate_scores":values}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("inputs",nargs="+",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(17)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,dtype=torch.bfloat16,attn_implementation="eager").cuda().eval()
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    run={"model":MODEL,"revision":REVISION,"dtype":"bfloat16","attention":"eager","hardware":torch.cuda.get_device_name(),
         "torch":str(torch.__version__),"transformers":transformers.__version__,"seed":17,"files":{}}
    with torch.inference_mode():
        for path in args.inputs:
            if not path.name.endswith("-inputs.jsonl"):
                raise ValueError(f"Expect blind inputs: {path.name}")
            start=time.monotonic(); outpath=args.out/path.name.replace("-inputs","-scores")
            rows=list(map(json.loads,path.read_text().splitlines()))
            assert len({r["id"] for r in rows})==len(rows)
            with outpath.open("w") as out:
                for i,row in enumerate(rows):
                    assert set(row)=={"id","history","operation","slot","options"}
                    out.write(json.dumps(evaluate(model,tok,row))+"\n")
                    if (i+1)%40==0:
                        out.flush();print(path.name,i+1,round(time.monotonic()-start,1),flush=True)
            run["files"][path.name]={"n":len(rows),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"seconds":time.monotonic()-start}
            (args.out/"meta.json").write_text(json.dumps(run,indent=2)+"\n")

if __name__=="__main__":
    main()
