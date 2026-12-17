"""One display per fixed-width CPU forward, using identical premises and IDs as infer.py."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from run import BLIND,DAYS,HERE,NAMES,ROOT,h,pad,rows,sha

def rss():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform=="darwin" else value*1024

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("export",choices=["float","quantized"])
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic();cpu=time.process_time()
    tokenizer=Tokenizer.from_file(str(ROOT/"tokenizer.json"));tokenizer.no_padding()
    splits={"heldout":BLIND,"archive":Path.home()/"bm-work/sites/admissibility-informer-reviews-20261203/stance/displays.jsonl"}
    inputs={};width=0
    for name,file in splits.items():
        by=[]
        for r in rows(file):
            id=h(json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(",",":")))
            value=r['value']
            target=("верный день — "+DAYS[value]) if value in DAYS else "верное время — "+value
            hypothesis="Сотрудник считает, что "+target+"."
            final="Сотрудник: "+r["reply"]
            history="\n".join(NAMES[m["role"]]+": "+m["content"] for m in r["context"])
            for view,text in (("reply",final),("history",history+"\n"+final)):
                e=tokenizer.encode(text,hypothesis)
                array=np.array([e.ids,e.attention_mask,e.type_ids],dtype=np.int64)
                width=max(width,array.shape[1])
                by.append((id,view,value,array))
        inputs[name]=by
    assert width<=512 and len(inputs["heldout"])==320 and len(inputs["archive"])==104
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    model=ROOT/(args.export+".onnx")
    session=ort.InferenceSession(str(model),sess_options=opts,providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()]==["input_ids","attention_mask"]
    labels=json.loads((ROOT/"config.json").read_bytes())["id2label"]
    setup_time=time.monotonic()-start
    receipts={}
    for name,by in inputs.items():
        t=time.monotonic();tcpu=time.process_time();pred=[]
        for id,view,value,array in by:
            arr=pad(array,width)
            z=session.run(None,{"input_ids":arr[0:1],"attention_mask":arr[1:2]})[0][0]
            probs=np.exp(z-z.max());probs/=probs.sum()
            pred.append(dict(id=id,view=view,value=value,label=labels[str(z.argmax())],probabilities={labels[str(i)]:float(x) for i,x in enumerate(probs)}))
        sec=time.monotonic()-t; cpusec=time.process_time()-tcpu
        file=args.out/(("fp32" if args.export=="float" else "int8-fixed")+"-"+name+".jsonl")
        tmp=file.with_suffix(".part")
        tmp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in pred))
        old=rows(HERE.parent/("predictions.jsonl" if name=="heldout" else "archive-predictions.jsonl"))
        assert [(r["id"],r["view"],r["value"]) for r in pred]==[(r["id"],r["view"],r["value"]) for r in old]
        tmp.replace(file)
        receipts[name]=dict(rows=len(by),wall_s=sec,cpu_s=cpusec,peak_process_rss_bytes=rss(),input_sha256=sha(splits[name]),output_sha256=sha(file))
    model_sha=sha(model)
    r=dict(export=args.export,model_sha256=model_sha,tokenizer=sha(ROOT/"tokenizer.json"),config=sha(ROOT/"config.json"),width=width,
           setup_wall_s=setup_time,total_wall_s=time.monotonic()-start,total_cpu_s=time.process_time()-cpu,max_rss_bytes=rss(),
           onnxruntime=ort.__version__,machine=platform.machine(),platform=platform.platform(),numpy=np.__version__,batch=1,intra_threads=4,
           inter_threads=1,provider=session.get_providers(),splits=receipts)
    (args.out/(args.export+"-fixed-receipt.json")).write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2))
if __name__=="__main__":main()
