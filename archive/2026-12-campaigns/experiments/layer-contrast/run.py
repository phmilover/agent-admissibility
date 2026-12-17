"""Static DoLa-inspired comparison on the fixed SGD correction replay."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def projections(model, ids, cache=None, generate=False):
    state = model.model(input_ids=ids, past_key_values=cache, use_cache=generate,
                        output_hidden_states=True, return_dict=True)
    mid = state.hidden_states[model.config.num_hidden_layers // 2][:, -1]
    final = model.lm_head(state.last_hidden_state[:, -1]).float()[0]
    early = model.lm_head(model.model.norm(mid)).float()[0]
    if not torch.isfinite(final).all() or not torch.isfinite(early).all():
        raise ValueError('Nonfinite vocabulary logits')
    return final, early, state.past_key_values


def scores(final, early):
    plausible = final >= final.max() + math.log(.1)
    contrast = final - early
    return {'final': final, 'final_mask': final.masked_fill(~plausible, -torch.inf),
            'contrast': contrast, 'contrast_mask': contrast.masked_fill(~plausible, -torch.inf)}


def choice(s, old, new):
    # Both excluded compares equal even though subtracting -inf would yield NaN.
    old_score, new_score = float(s[old]), float(s[new])
    return int(new_score > old_score) + .5 * int(new_score == old_score)


def generate_value(model, tok, prefix, contrast, parse_value):
    ids = torch.tensor([prefix], device=model.device)
    generated = []
    cache = None
    for _ in range(24):
        final, early, cache = projections(model, ids, cache, generate=True)
        distribution = scores(final,early)['contrast_mask'] if contrast else final
        token = int(distribution.argmax())
        generated.append(token)
        text = tok.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        parsed = parse_value(text)
        if parsed is not None or token == tok.eos_token_id:
            return {'value': parsed, 'raw': text}
        ids = torch.tensor([[token]],device=model.device)
    return {'value': None, 'raw': text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grounding-script',type=Path,required=True)
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('grounding', args.grounding_script)
    grounding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grounding)
    torch.manual_seed(17)
    model = AutoModelForCausalLM.from_pretrained(grounding.MODEL,revision=grounding.REVISION,
                    dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
    tok = AutoTokenizer.from_pretrained(grounding.MODEL,revision=grounding.REVISION)
    rows = [json.loads(line) for line in args.cases.read_text().splitlines()]
    assert len(rows)==len({r['id'] for r in rows})==192
    test = [r['id'] for r in rows if r['split']=='test']
    free = set(sorted(test,key=lambda s:hashlib.sha256(s.encode()).digest())[:24])
    assert len(test)==96 and len(free)==24
    start=time.monotonic()
    with torch.inference_mode(), args.output.open('w') as stream:
        for i,row in enumerate(rows):
            prefix, _ = grounding.make_prefix(row,tok)
            tokens = [tok.encode(json.dumps(row[key],ensure_ascii=False)[1:],add_special_tokens=False)
                      for key in ('stale','current')]
            # The terminal quote makes literal-prefix value pairs distinct.
            divergence = next(j for j,(a,b) in enumerate(zip(*tokens)) if a!=b)
            typed = prefix+tokens[0][:divergence]
            old,new = (s[divergence] for s in tokens)
            final,early,_=projections(model,torch.tensor([typed],device=model.device))
            variants=scores(final,early)
            record={'id':row['id'],'split':row['split'],'service':row['service'],'slot':row['slot'],
                    'divergence':divergence,'stale_token':old,'current_token':new,
                    'final_max':float(final.max()),'final_logits':[float(final[old]),float(final[new])],
                    'mid_logits':[float(early[old]),float(early[new])],
                    'scores':{k:choice(s,old,new) for k,s in variants.items()}}
            if row['id'] in free:
                record['generated']={k:generate_value(model,tok,prefix,k=='contrast_mask',grounding.read_value)
                                     for k in ('final','contrast_mask')}
            stream.write(json.dumps(record)+'\n')
            stream.flush()
            if (i+1)%24==0:
                print(i+1,round(time.monotonic()-start,1),flush=True)
    meta={'model':grounding.MODEL,'revision':grounding.REVISION,'layer':model.config.num_hidden_layers//2,
          'hardware':torch.cuda.get_device_name(),'dtype':'bfloat16','torch':torch.__version__,
          'transformers':transformers.__version__,'seed':17,'seconds':time.monotonic()-start,
          'data_sha256':hashlib.sha256(args.cases.read_bytes()).hexdigest()}
    args.output.with_suffix('.meta.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    main()
