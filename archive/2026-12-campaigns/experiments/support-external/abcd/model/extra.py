"""Run an independently frozen additional packet without altering the primary archive."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlparse
import run

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('cases',type=Path,help='JSON array of {id,field,turns[{role,text}]}')
p.add_argument('sha256',help='Frozen SHA256 of input bytes')
p.add_argument('output',type=Path)
p.add_argument('--endpoint',default='http://127.0.0.1:18084/v1/chat/completions')
p.add_argument('--model',default='qwen3.8-27b')
a=p.parse_args()
if urlparse(a.endpoint).hostname not in {'localhost','127.0.0.1','::1'}: p.error('Only loopback serving is allowed')
if a.output.resolve()==(run.BASE/'model').resolve(): p.error('Must use a separate archive')
blob=a.cases.read_bytes()
if run.digest(blob)!=a.sha256: p.error('Input fingerprint differs')
rows=json.loads(blob)
if not isinstance(rows,list) or not rows or len({r['id'] for r in rows})!=len(rows): p.error('Expected distinct units')
for r in rows:
    if set(r)!={'id','field','turns'} or r['field'] not in run.LABELS or not r['turns']: p.error('Unexpected unit')
    if not all(set(t)=={'role','text'} and t['role'] in {'customer','agent'} and isinstance(t['text'],str) for t in r['turns']): p.error('Unexpected turn')
results=run.run(rows,a.endpoint,a.model,a.output)
if any(r['status']=='transport_error' for r in results): raise SystemExit(2)
