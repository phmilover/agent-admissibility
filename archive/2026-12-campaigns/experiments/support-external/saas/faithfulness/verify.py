"""Reconstruct the native A request for each blind item before returning the GPU."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from experiment import key, read

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'model'))
import native


def verify(root):
    inputs=read(root/'blind.jsonl')
    outputs=key(read(root/'model/native.jsonl'),'id','mode')
    manifest=json.loads((root/'model/manifest.json').read_text())
    if manifest['n']!=len(inputs) or manifest['transcripts_sha256']!=native.digest(native.packed(inputs)):
        raise ValueError('input checksum mismatch')
    if set(outputs)!={(r['id'],'A') for r in inputs}:
        raise ValueError('incomplete or unexpected score IDs')
    statuses=Counter()
    for r in inputs:
        o=outputs[r['id'],'A']
        request=native.request_body(r['turns'],'A',manifest['model'])
        if o['request_sha256']!=native.digest(native.packed(request)):
            raise ValueError('changed request')
        if o['raw'] is not None:
            status,pred,warnings=native.parse(o['raw'],'A',r['turns'])
            if (o['status'],o['prediction'],o['source_warnings'])!=(status,pred,warnings):
                raise ValueError('stored model output does not match parser')
        statuses[o['status']]+=1
    paths=['blind.jsonl','local.jsonl','model/manifest.json','model/native.jsonl']
    return dict(inputs=len(inputs),statuses=dict(statuses),sha256={
        p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a.root),indent=2,sort_keys=True))
