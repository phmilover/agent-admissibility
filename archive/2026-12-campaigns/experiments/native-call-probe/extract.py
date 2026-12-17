"""Re-encode exact sampled tokens, record per-call features from 1-indexed layers 5,10,... ."""
import argparse
import hashlib
import json
from pathlib import Path

from harness import MODEL,REVISION

OPEN, CLOSE = 151657,151658  # verified pinned tokenizer special tokens


def call_positions(ids, decode):
    """Offsets relative to the generated portion, inclusive; EOS and trailing speech excluded."""
    if ids.count(OPEN)!=1 or ids.count(CLOSE)!=1:
        return None
    opening,closing=ids.index(OPEN),ids.index(CLOSE)
    if opening>=closing:
        return None
    body=ids[opening+1:closing]
    text=decode(body)
    end=len(text.rstrip())
    if not end or text[end-1]!="}":
        return None
    # Decoding prefix lengths is deliberately avoided on UTF-8 fragments: find the last
    # non-whitespace token from the end, and require it contains the final JSON brace.
    for i in range(len(body)-1,-1,-1):
        token_text=decode([body[i]]).rstrip()
        if token_text:
            if token_text[-1]!="}":
                return None
            return opening,opening+1+i,closing
    return None


def main():
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    parser=argparse.ArgumentParser()
    parser.add_argument("generated",type=Path)
    parser.add_argument("outdir",type=Path)
    args=parser.parse_args()
    args.outdir.mkdir(parents=True,exist_ok=False)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    assert tok.convert_tokens_to_ids("<tool_call>")==OPEN and tok.convert_tokens_to_ids("</tool_call>")==CLOSE
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,attn_implementation="eager").eval().to("cuda")
    layers=list(range(5,model.config.num_hidden_layers+1,5))
    # Hooks obtain block outputs even for a terminal block that HF hidden_states normalizes.
    index, vectors=[],[]
    decode=lambda ids:tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    rows=[json.loads(line) for line in args.generated.read_text().splitlines()]
    with torch.inference_mode():
        for r in rows:
            ids=r["generated_ids"]
            p=call_positions(ids,decode)
            record={"id":r["id"],"kind":r["parsed"]["kind"],"positions":None,"vector_row":None}
            index.append(record)
            complete=p is not None and r["finish_reason"]!="length"
            eligible=complete and r["parsed"]["kind"]=="call"
            if complete:
                opening,body_end,closing=p
                record["positions"]={"open":opening,"last_json":body_end,"close":closing}
                record["mean_nll"]=-sum(r["token_logp"][opening:closing+1])/(closing-opening+1)
                record["min_top2"]=min(r["top2_margin"][opening:closing+1])
                record["call_tokens"]=closing-opening+1
            prompt=r["prompt_ids"]
            source=torch.tensor([prompt+ids],device="cuda")
            saved={}
            def hook(i):
                def collect(_module,_args,output):
                    z=output[0] if isinstance(output,tuple) else output
                    saved[i]=z[0,[len(prompt)+body_end,len(prompt)+closing]].float().cpu().numpy()
                return collect
            handles=[model.model.layers[i-1].register_forward_hook(hook(i)) for i in layers] if eligible else []
            try:
                hidden=model.model(input_ids=source,use_cache=False).last_hidden_state
            finally:
                for h in handles:
                    h.remove()
            # Position t-1 predicts emitted token t. The serving log probabilities remain the
            # primary confidence measure. These unnormalized HF replay logits are separate.
            predictions=hidden[0,len(prompt)-1:source.shape[1]-1]
            emitted,top_ids,top_values=[],[],[]
            for offset in range(0,len(ids),32):
                scores=model.lm_head(predictions[offset:offset+32]).float()
                selected=source[0,len(prompt)+offset:len(prompt)+offset+len(scores)]
                best=scores.topk(2,dim=-1)
                emitted.extend(scores.gather(1,selected[:,None]).flatten().tolist())
                top_ids.extend(best.indices.tolist())
                top_values.extend(best.values.tolist())
            assert len(emitted)==len(ids) and np.isfinite(emitted).all() and np.isfinite(top_values).all()
            record["replay_emitted_logit"]=emitted
            record["replay_top2_ids"]=top_ids
            record["replay_top2_logits"]=top_values
            if not eligible:
                continue
            z=np.stack([saved[i] for i in layers])
            if not np.isfinite(z).all():
                raise RuntimeError("nonfinite hidden activations")
            record["vector_row"]=len(vectors)
            vectors.append(z)
    if vectors:
        np.save(args.outdir/"vectors.npy",np.stack(vectors))
    (args.outdir/"index.jsonl").write_text("".join(json.dumps(r)+"\n" for r in index))
    meta={"model":MODEL,"revision":REVISION,"layers":layers,"position_axis":["last_json","close"],"seed":17,
          "dtype":"bfloat16","torch":torch.__version__,"transformers":transformers.__version__,"gpu":torch.cuda.get_device_name(),
          "generated_sha256":hashlib.sha256(args.generated.read_bytes()).hexdigest(),"calls_with_vectors":len(vectors)}
    (args.outdir/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
