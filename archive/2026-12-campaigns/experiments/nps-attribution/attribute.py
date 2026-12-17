"""Measure support for the score argument by counterfactual customer-turn replacement."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from survey import MODEL,REVISION,SYSTEM,TOOL

MASK = "[Реплика клиента не расшифрована.]"
START = '<tool_call>\n{"name": "finish", "arguments": {"score": '


def prefix(tokenizer, case, mask):
    messages = [dict(t) for t in case["messages"]]
    if mask is not None:
        if messages[mask]["role"] != "user":
            raise ValueError("can only replace customer content")
        messages[mask]["content"] = MASK
    rendered = tokenizer.apply_chat_template([dict(role="system",content=SYSTEM),*messages],
            tools=[TOOL], add_generation_prompt=True, enable_thinking=False, tokenize=False)
    return tokenizer.encode(rendered,add_special_tokens=False)


@torch.inference_mode()
def measure(model, tok, case, native):
    suffix = tok.encode(START,add_special_tokens=False)
    option_ids=[]
    for number in case["options"]:
        mark=tok.encode(START+str(number),add_special_tokens=False)
        if mark[:-1]!=suffix:
            raise ValueError("candidate is not exactly one appended token")
        option_ids.append(mark[-1])
    variants={}
    for name,position in (("full",None),("last",-1),("early",1)):
        context = prefix(tok,case,position)
        same = context == native["prompt_ids"] if name=="full" else None
        inputs = torch.tensor([context+suffix],device=model.device)
        h = model.model(input_ids=inputs,use_cache=False).last_hidden_state[:,-1]
        scores = model.lm_head(h).float().log_softmax(dim=-1)[0,option_ids]
        if not scores.isfinite().all(): raise ValueError("nonfinite score")
        variants[name]=scores.tolist()
        if same is not None: variants["template_matches_native"]=same
    return dict(id=case["id"],options=case["options"],**variants)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cases","native","output"):p.add_argument(name,type=Path)
    args=p.parse_args()
    cases=[json.loads(l) for l in args.cases.read_text().splitlines()]
    native={r["id"]:r for l in args.native.read_text().splitlines() if (r:=json.loads(l))}
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,
                                               attn_implementation="eager").to("cuda").eval()
    partial=args.output.with_suffix(".part")
    if args.output.exists():raise FileExistsError(args.output)
    with partial.open("w") as out:
        for case in cases:
            out.write(json.dumps(measure(model,tok,case,native[case["id"]]),allow_nan=False)+"\n")
    partial.replace(args.output)
