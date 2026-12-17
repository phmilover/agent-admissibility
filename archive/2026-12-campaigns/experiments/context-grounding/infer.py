"""Measure two-source context use during scoring of proposed slot values."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
SYSTEM = 'Extract the currently requested argument value from the dialogue. Use the latest correction. Return a JSON object with exactly the specified key and a string value. Normalize dates and times as appropriate.'


def make_prefix(row, tokenizer):
    messages = [{"role":"system","content":SYSTEM}] + [r.copy() for r in row["history"]]
    messages[-1]["content"] += f'\n[Operation: {row["call"]}. Key: {row["slot"]}.]'
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + '{"' + row["slot"] + '":"'
    encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    spans = []
    end = len(text)
    for turn in reversed(row["history"][-2:]):
        start = text.rindex(turn["content"], 0, end)
        stop = start + len(turn["content"])
        span = [i for i,(l,r) in enumerate(encoded.offset_mapping) if r > start and l < stop]
        assert span
        spans.append(span)
        end = start
    return encoded.input_ids, spans


def jsd(before, after):
    log_p = F.log_softmax(before.float(), dim=-1)
    log_q = F.log_softmax(after.float(), dim=-1)
    log_m = torch.logaddexp(log_p,log_q) - math.log(2)
    return 0.5 * ((log_p.exp() * (log_p - log_m)).sum(-1) + (log_q.exp() * (log_q - log_m)).sum(-1))


def ecs(attention, states, positions, span):
    # All heads at the chosen layer; source and generated states are final-layer vectors.
    source = torch.tensor(span,device=attention.device)
    weights = attention[:,positions,:].index_select(-1,source)
    keys = source[weights.topk(max(1, int(0.1 * len(span))),dim=-1).indices]
    pooled = states[keys].float().mean(-2)
    return F.cosine_similarity(pooled,states[positions].float().unsqueeze(0),dim=-1).mean().item()


def read_value(raw):
    try:
        # Handles escaped quotes, rejects output without a closing quote.
        value,_ = json.JSONDecoder().raw_decode('"'+raw)
        return value if isinstance(value,str) else None
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases",type=Path,default=Path("cases.jsonl"))
    parser.add_argument("--output",type=Path,default=Path("observations.jsonl"))
    args = parser.parse_args()
    torch.manual_seed(17)
    model = AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,dtype=torch.bfloat16,attn_implementation="eager").cuda().eval()
    tok = AutoTokenizer.from_pretrained(MODEL,revision=REVISION,padding_side="left")
    layer = model.config.num_hidden_layers//2
    metadata={"model":MODEL,"revision":REVISION,"layer":layer,"hardware":torch.cuda.get_device_name(),"seed":17,
              "torch":str(torch.__version__),"transformers":transformers.__version__,"dtype":"bfloat16"}
    rows=[json.loads(l) for l in args.cases.read_text().splitlines()]
    clock=time.monotonic()
    with args.output.open("w") as out, torch.inference_mode():
        for i,row in enumerate(rows):
            prefix,spans=make_prefix(row,tok)
            tokens=[tok.encode(json.dumps(row[key],ensure_ascii=False)[1:-1],add_special_tokens=False) for key in ["stale","current"]]
            assert min(map(len,tokens))>0
            longest=max(map(len,tokens))
            ids=torch.tensor([prefix+t+[tok.pad_token_id]*(longest-len(t)) for t in tokens],device="cuda")
            mask=torch.tensor([[1]*(len(prefix)+len(t))+[0]*(longest-len(t)) for t in tokens],device="cuda")
            captured={}
            def before_ffn(module,args):
                captured["mid"]=args[0]
            block=model.model.layers[layer]
            hook=block.post_attention_layernorm.register_forward_pre_hook(before_ffn)
            try:
                res=model(ids,attention_mask=mask,output_attentions=True,output_hidden_states=True,use_cache=False)
            finally:
                hook.remove()
            observations=[]
            for j,(key,tokens_j) in enumerate(zip(["stale","current"],tokens)):
                pos=torch.arange(len(prefix),len(prefix)+len(tokens_j),device="cuda")
                previous=pos-1
                dist=res.logits[j,previous,:].float()
                target=torch.tensor(tokens_j,device="cuda")
                grounded=[ecs(res.attentions[layer][j],res.hidden_states[-1][j],pos,s) for s in spans]
                mid=captured["mid"][j,pos]
                after=res.hidden_states[layer+1][j,pos]
                divergence=jsd(model.lm_head(model.model.norm(mid)),model.lm_head(model.model.norm(after)))
                value=row[key].casefold()
                observations.append({"kind":key, "n_tokens":len(tokens_j),"ecs_update":grounded[0],"ecs_prior":grounded[1],
                    "pks":divergence.mean().item(),"logp":F.log_softmax(dist,dim=-1).gather(1,target[:,None]).mean().item(),
                    "maxlogit":dist.max(-1).values.mean().item(),"in_update":int(value in row["history"][-1]["content"].casefold()),
                    "in_earlier":int(any(value in t["content"].casefold() for t in row["history"][:-1]))})
            if not all(math.isfinite(c[k]) for c in observations for k in ("logp", "maxlogit", "ecs_prior", "ecs_update", "pks")):
                raise ArithmeticError(f"Nonfinite observation in {row['id']}")
            del res,captured
            prompt=ids[:1,:len(prefix)]
            generated=model.generate(prompt,attention_mask=torch.ones_like(prompt),max_new_tokens=16,do_sample=False,
                                     pad_token_id=tok.pad_token_id,use_cache=True)
            raw=tok.decode(generated[0,len(prefix):],skip_special_tokens=True)
            predicted=read_value(raw)
            out.write(json.dumps({"id":row["id"],"split":row["split"],"service":row["service"],"raw":raw,
                "generated":predicted,"generation_outcome":next((k for k in ("current","stale") if predicted is not None and
                predicted.casefold()==row[k].casefold()),"other"),"candidates":observations},ensure_ascii=False)+"\n")
            out.flush()
            if (i+1)%16==0:print(i+1, round(time.monotonic()-clock,1),flush=True)
    metadata["inference_seconds"]=time.monotonic()-clock
    args.output.with_suffix(".meta.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":
    main()
