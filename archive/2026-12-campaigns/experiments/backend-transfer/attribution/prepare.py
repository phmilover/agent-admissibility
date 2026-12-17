"""Write a diagnostic manifest separate from native messages and all reference labels."""
import json
from pathlib import Path
ROOT=Path(__file__).parent
def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]
def write(path,rows):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
if __name__=='__main__':
    source=read(ROOT.parent.parent/'nps-attribution/inflected-cases.jsonl')
    native={r['id']:r['messages'] for r in read(ROOT.parent/'cases.jsonl') if r['scenario']=='nps'}
    assert len(source)==len(native)==48
    assert all(r['messages']==native[r['id']] for r in source)
    write(ROOT/'diagnostic-cases.jsonl',[{'id':r['id'],'messages':r['messages']} for r in source])
    write(ROOT/'candidate-pairs.jsonl',[{'id':r['id'],'options':r['options']} for r in source])
