"""Fresh reader sessions across all window sizes, including a new baseline."""
import importlib.util
import random
from concurrent.futures import ThreadPoolExecutor
from windows import H, links,enc
parent=H.parent/'audit.py'
spec=importlib.util.spec_from_file_location('quote_reader',parent)
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
MODELS=['gpt-6.1-sol','gpt-6.2-astra']
def main():
    data=links()
    views={r['screen']:r['display'] for r in data}
    reader.ARC=reader.ARC/'context-window-readers'
    (reader.ARC/'quote-audit').mkdir(parents=True,exist_ok=True)
    jobs=[(m,i,d) for m in MODELS for i,d in views.items()]
    random.Random(1471).shuffle(jobs)
    print(len(jobs),'fresh requests',flush=True)
    with ThreadPoolExecutor(12) as pool:
        votes={(m,i):v for m,i,v in pool.map(reader.read,jobs)}
    for r in data:r['votes']={m:votes[m,r['screen']] for m in MODELS}
    (H/'judgments.jsonl').write_bytes(b''.join(enc(r)+b'\n' for r in data))
if __name__=='__main__':main()
