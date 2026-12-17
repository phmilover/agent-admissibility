"""Replay a separate blinded input file with just the frozen A configuration."""
import argparse
from pathlib import Path
from urllib.parse import urlparse
import native

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('cases',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--endpoint',default='http://127.0.0.1:18084/v1/chat/completions')
p.add_argument('--model',default='qwen3.8-27b')
a=p.parse_args()
if urlparse(a.endpoint).hostname not in {'localhost','127.0.0.1','::1'}:
    p.error('Only a loopback endpoint can be used')
rows=native.run(native.load(a.cases),a.endpoint,a.model,a.output,only_a=True)
if any(r['status']=='transport_error' for r in rows): raise SystemExit(2)
