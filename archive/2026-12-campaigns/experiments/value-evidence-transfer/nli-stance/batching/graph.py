"""Count ONNX NodeProto op types by reading protobuf wire fields, skipping initializers."""
from collections import Counter
import json
import mmap
from pathlib import Path
import sys
def varint(buf,i):
    v=0
    for shift in range(0,70,7):
        b=buf[i];i+=1;v|=(b&127)<<shift
        if b<128:return v,i
    raise ValueError("Invalid varint")
def fields(buf,start,stop):
    i=start
    while i<stop:
        key,i=varint(buf,i)
        tag,wire=divmod(key,8)
        if wire==0:
            _,i=varint(buf,i)
        elif wire in (1,5):
            i+=8 if wire==1 else 4
        elif wire==2:
            n,i=varint(buf,i);j=i+n;assert j<=stop
            yield tag,i,j;i=j
        else:raise ValueError(wire)
    assert i==stop
def ops(path):
    counts=Counter()
    with path.open("rb") as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as buf:
        for t,i,j in fields(buf,0,len(buf)):
            if t==7:
                for nt,a,b in fields(buf,i,j):
                    if nt!=1:continue
                    for typ,left,right in fields(buf,a,b):
                        if typ==4:
                            counts[buf[left:right].decode()]+=1
    assert counts
    return counts
if __name__=="__main__":
    path=Path(sys.argv[1])
    out={p.stem:ops(p) for p in (path/'quantized.onnx',path/'float.onnx') if p.exists()}
    print(json.dumps(out,indent=2,sort_keys=True))
