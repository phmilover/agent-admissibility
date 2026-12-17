"""Expose the first per-tensor scale as a second output in a temporary ONNX graph."""
import json
import mmap
import tempfile
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from graph import fields
from run import HERE,ROOT,encode,h,pad,rows

def vi(n):
    v=bytearray()
    while n>=128:
        v.append(128+(n&127));n>>=7
    v.append(n)
    return bytes(v)
def fld(tag,data):
    return vi((tag<<3)|2)+vi(len(data))+data
def instrument(path,out,all_nodes):
    with path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as buf:
        for t,i,j in fields(buf,0,len(buf)):
            if t!=7:continue
            names=[]
            for nt,a,b in fields(buf,i,j):
                if nt!=1:continue
                node=list(fields(buf,a,b))
                if any(k==4 and buf[x:y]==b'DynamicQuantizeLinear' for k,x,y in node):
                    names.append([buf[x:y] for k,x,y in node if k==2][1])
                    if not all_nodes:break
            assert names
            if "--second" in sys.argv:names=names[1:2]
            extra=b"".join(fld(12,fld(1,name)+fld(2,fld(1,b'\x08\x01'+fld(2,b'')))) for name in names)
            start=i-len(vi(j-i))-1
            assert buf[start:i]==b'\x3a'+vi(j-i)
            with out.open("wb") as target:
                target.write(buf[:start]);target.write(b'\x3a'+vi(j-i+len(extra)))
                target.write(memoryview(buf)[i:j]);target.write(extra);target.write(buf[j:])
            return [n.decode() for n in names]
    raise ValueError("No GraphProto")

def main():
    all_nodes="--all" in sys.argv
    second="--second" in sys.argv
    ids,enc=encode(); logs=rows(HERE/"quantized-logits.jsonl")[:2]
    lengths=[x.shape[1] for x in enc];width=max(lengths)
    order=sorted(range(len(ids)),key=lambda i:(lengths[i],ids[i]));results=[]
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'inspect.onnx'
        scale=instrument(ROOT/'quantized.onnx',path,all_nodes or second)
        opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
        sess=ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"])
        assert [o.name for o in sess.get_outputs()][1:]==scale
        for r in logs:
            i=ids.index((r['id'],r['view']));x=pad(enc[i],width);peers=[j for j in order if j!=i]
            for n,neighbors in [('C',[i]*7),('D',peers[:7]),('E',peers[-7:])]:
                group=np.stack([x]+[pad(enc[j],width) for j in neighbors])
                logits,*scale_out=sess.run(None,{'input_ids':group[:,0,:],'attention_mask':group[:,1,:]})
                results.append(dict(id=r['id'],view=r['view'],condition=n,scale=[float(s.item()) for s in scale_out] if all_nodes else float(scale_out[0].item()),
                         max_probe_logit_delta=float(np.max(np.abs(logits[0]-np.asarray(r['logits'][n]))))))
    (HERE/('all-scales.json' if all_nodes else 'second-scale.json' if second else 'scale-results.json')).write_text(json.dumps(dict(output=scale if all_nodes else scale[0],results=results),indent=2)+"\n")
if __name__=="__main__":main()
