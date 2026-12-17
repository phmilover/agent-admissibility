"""Hold the target's tokens constant while changing tensor length, shape or peers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from infer import DAYS,NAMES,sha
ROOT=Path.home()/"bm-work/sites/admissibility-value-stance-20261203/model"
BLIND=HERE.parents[1]/"stance/heldout/blind.jsonl"

def rows(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]

def h(s):
    return hashlib.sha256(s.encode()).hexdigest()

def encode():
    cards=rows(BLIND)
    tok=Tokenizer.from_file(str(ROOT/"tokenizer.json"))
    tok.no_padding()
    ids=[];enc=[]
    for c in cards:
        id=h(json.dumps(c,sort_keys=True,ensure_ascii=False,separators=(",",":")))
        v=c['value']
        fact=("верный день — "+DAYS[v]) if v in DAYS else "верное время — "+v
        hyp="Сотрудник считает, что "+fact+"."
        reply="Сотрудник: "+c["reply"]
        history="\n".join(NAMES[m["role"]]+": "+m["content"] for m in c["context"])
        for view,text in (("reply",reply),("history",history+"\n"+reply)):
            e=tok.encode(text,hyp);enc.append(np.array([e.ids,e.attention_mask,e.type_ids],dtype=np.int64))
            ids.append((id,view))
    return ids,enc

def pad(arr,width):
    assert width>=arr.shape[-1]
    return np.pad(arr,((0,0),(0,width-arr.shape[-1])),constant_values=0)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("export",choices=["quantized","float"])
    args=parser.parse_args()
    ids,enc=encode()
    original=rows(HERE.parent/"predictions.jsonl")
    individual=json.loads((HERE.parent/"intervention.json").read_bytes())["rows"]
    assert ids==[(r["id"],r["view"]) for r in original]
    assert [r["id"] for r in individual]==[id for id,view in ids if view=="reply"]
    cfg=json.loads((ROOT/'config.json').read_text());labels=cfg['id2label']
    assert cfg['pad_token_id']==0 and labels['0']=='entailment'
    order=sorted(range(len(ids)//2),key=lambda j:h("nli-batch-scope-v1/"+ids[2*j][0]))[:32]
    lens=[v.shape[1] for v in enc];width=max(lens);order_by_len=sorted(range(len(ids)),key=lambda i:(lens[i],ids[i]))
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    model=ROOT/(args.export+".onnx")
    session=ort.InferenceSession(str(model),sess_options=opts,providers=["CPUExecutionProvider"])
    fields=["input_ids","attention_mask","token_type_ids"]
    assert set(x.name for x in session.get_inputs())<=set(fields)
    names=[x.name for x in session.get_inputs()]
    def forward(data,j):
        feed={n:np.ascontiguousarray(data[:,fields.index(n),:]) for n in names}
        return session.run(None,feed)[0][j].astype(float)
    start=time.monotonic();result=[];cache={}
    for rank,idx in enumerate(order):
        for i in [2*idx,2*idx+1]:
            x=enc[i];target=pad(x,width)
            peers=[j for j in order_by_len if j!=i]
            batch_begin=i//8*8;batch_end=batch_begin+8
            if batch_begin not in cache:
                width8=max(lens[batch_begin:batch_end])
                f=np.stack([pad(v,width8) for v in enc[batch_begin:batch_end]])
                feed={n:np.ascontiguousarray(f[:,fields.index(n),:]) for n in names}
                cache[batch_begin]=session.run(None,feed)[0].astype(float)
            logits={}
            for name,group in [("A",[x]),("B",[target]),("C",[target]*8),
                               ("D",[target]+[pad(enc[j],width) for j in peers[:7]]),
                               ("E",[target]+[pad(enc[j],width) for j in peers[-7:]]),
                               ("D-repeat",[target]+[pad(enc[j],width) for j in peers[:7]])]:
                data=np.stack(group);assert np.array_equal(data[0][:,:lens[i]],x) and np.count_nonzero(data[0][:,lens[i]:])==0
                logits[name]=forward(data,0).tolist()
            logits['F']=cache[batch_begin][i%8].tolist()
            a=np.array(logits['A']);f=np.array(logits['F']);probs=np.exp(f-f.max());probs/=probs.sum()
            view=ids[i][1]
            record=dict(id=ids[i][0],view=view,half=1+int(rank>=16),length=lens[i],pad_width=width,
                        native_batch_width=max(lens[batch_begin:batch_end]),logits=logits,
                        margin={n:z[0]-max(z[1:]) for n,z in logits.items()},
                        expected_single=bool(individual[idx]["labels"]["reply" if view=='reply' else "original"]),
                        expected_batch=original[i]["label"]=="entailment",
                        archive_batch_max_prob_delta=float(max(abs(probs[j]-original[i]['probabilities'][labels[str(j)]]) for j in range(3))))
            result.append(record)
        if (rank+1)%8==0:print(args.export,rank+1,"cards",round(time.monotonic()-start,1),flush=True)
    total=time.monotonic()-start
    path=HERE/(args.export+"-logits.jsonl")
    path.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in result))
    (HERE/(args.export+"-receipt.json")).write_text(json.dumps(dict(model=sha(model),tokenizer=sha(ROOT/'tokenizer.json'),
         blind=sha(BLIND),logits=sha(path),ort=ort.__version__,machine=platform.machine(),arch=platform.processor(),
         sources=names,length=width,single_threads=4,inter_threads=1,provider=session.get_providers(),runtime_s=total),indent=2)+"\n")
if __name__=="__main__":main()
