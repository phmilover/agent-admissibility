"""Swap aligned residual states while both prompt rows contain identical monetary tokens."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import torch

MODEL="Qwen/Qwen3-8B"
REVISION="b968826d9c46dd6066d109eabc6255188de91218"


def replace(positions, identity):
    def hook(module, inputs, output):
        h=output[0] if isinstance(output,tuple) else output
        if h.shape[0]!=2:
            raise ValueError("Expected two counterfactual contexts")
        changed=h.clone()
        changed[:,positions,:]=h[:,positions,:] if identity else h.flip(0)[:,positions,:]
        return (changed,*output[1:]) if isinstance(output,tuple) else changed
    return hook


@torch.inference_mode()
def measure(model,record,label_ids):
    first,second=record["pair"]
    assert first["correct"]!=second["correct"]
    tokens=torch.tensor([first["input_ids"],second["input_ids"]],device=model.device)
    def logits():
        last=model.model(input_ids=tokens,use_cache=False).last_hidden_state[:,-1]
        scores=model.lm_head(last).float()
        values=scores[:,label_ids[0]]-scores[:,label_ids[1]]
        if not values.isfinite().all():
            raise ValueError("Nonfinite A/B margin")
        return values.tolist()
    blocks=model.model.layers
    if len(blocks)!=36:
        raise ValueError("Unexpected transformer depth")
    def patch(layer,positions,identity=False):
        handle=blocks[layer-1].register_forward_hook(replace(positions,identity))
        try:return logits()
        finally:handle.remove()
    p=first["positions"]
    nums=[p["num1"],p["num2"]];after=[p["next1"],p["next2"]]
    result=dict(base=logits(),identity=patch(18,nums,True),prefix=patch(18,[0]),
                last=patch(36,[-1]),num1=patch(18,nums[:1]),num2=patch(18,nums[1:]))
    for layer in (9,18,27):
        result[f"numbers_{layer}"]=patch(layer,nums)
        result[f"after_{layer}"]=patch(layer,after)
    for check,wanted in [(result["identity"],result["base"]),(result["prefix"],result["base"]),
                         (result["last"],result["base"][::-1])]:
        if max(abs(x-y) for x,y in zip(check,wanted))>1.e-4:
            raise ValueError(f"Failed intervention control: {check} vs {wanted}")
    return result


def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("inputs",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--weights",default=MODEL);args=p.parse_args()
    frozen=json.loads((args.inputs/"freeze.json").read_bytes()); data=(args.inputs/"pairs.jsonl").read_bytes()
    assert sha256(data).hexdigest()==frozen["sha256"]
    tok=AutoTokenizer.from_pretrained(args.weights,revision=REVISION)
    labels=[tok.encode(x,add_special_tokens=False) for x in "AB"]
    assert labels==[frozen["labels"][x] for x in "AB"]
    model=AutoModelForCausalLM.from_pretrained(args.weights,revision=REVISION,torch_dtype=torch.bfloat16,
                                              attn_implementation="eager").to("cuda").eval()
    args.out.mkdir(parents=True,exist_ok=True)
    records=args.out/"records";records.mkdir(exist_ok=True)
    manifest=dict(model=MODEL,revision=REVISION,seed=532,inputs=frozen["sha256"],
                  runner=sha256(Path(__file__).read_bytes()).hexdigest(),transformers=transformers.__version__,
                  torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0))
    mp=args.out/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise ValueError("Changed run")
    mp.write_text(json.dumps(manifest,indent=2))
    torch.manual_seed(manifest["seed"])
    outputs=[]
    for idx,row in enumerate(map(json.loads,data.splitlines())):
        dest=records/f"{idx:03}.json"
        if not dest.exists():
            scores=measure(model,row,[v[0] for v in labels])
            out={k:v for k,v in row.items() if k!="pair"}
            out.update(labels=[r["correct"] for r in row["pair"]],margins=scores)
            tmp=dest.with_suffix(".part");tmp.write_text(json.dumps(out,ensure_ascii=False));tmp.replace(dest)
        outputs.append(json.loads(dest.read_bytes()))
    assert len(outputs)==frozen["pairs"]
    tmp=args.out/"scores.part";tmp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in outputs))
    tmp.replace(args.out/"scores.jsonl")


if __name__=="__main__":
    main()
