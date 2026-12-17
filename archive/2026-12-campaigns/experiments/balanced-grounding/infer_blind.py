"""Run the pinned shared inference program on shuffled values without exposing a scoring key."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',nargs='+',type=Path,required=True)
    parser.add_argument('--neutral',type=Path,required=True)
    parser.add_argument('--grounding',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    ids=set()
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        cache=Path(temp)
        with (cache/'rows.jsonl').open('w') as stream:
            for path in args.inputs:
                for line in path.read_text().splitlines():
                    row=json.loads(line)
                    assert set(row)=={'id','history','operation','slot','options'} and len(row['options'])==2
                    assert row['id'] not in ids
                    ids.add(row['id'])
                    # Names are positional adapter fields for the shared program and have no association with gold.
                    adapted=dict(id=row['id'],split='blind',service='',call=row['operation'],slot=row['slot'],
                          history=row['history'],stale=row['options'][0],current=row['options'][1])
                    stream.write(json.dumps(adapted,ensure_ascii=False)+'\n')
        subprocess.run([sys.executable,str(args.neutral),'--cases',str(cache/'rows.jsonl'),'--output',str(cache/'raw.jsonl')],
                 env={**os.environ,'GROUNDING_INFER':str(args.grounding.resolve())},check=True)
        with (cache/'clean.jsonl').open('w') as stream:
            seen=set()
            for line in (cache/'raw.jsonl').read_text().splitlines():
                r=json.loads(line);assert r['id'] in ids and r['id'] not in seen;seen.add(r['id'])
                assert [c['kind'] for c in r['candidates']]==['stale','current']
                choices=[{k:v for k,v in c.items() if k!='kind'} for c in r['candidates']]
                stream.write(json.dumps(dict(id=r['id'],generated=r['generated'],raw=r['raw'],choices=choices),
                                        ensure_ascii=False)+'\n')
            assert seen==ids
        meta=json.loads((cache/'raw.meta.json').read_text())
        meta['hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*args.inputs,args.neutral,args.grounding]}
        (cache/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
        (cache/'meta.json').replace(args.output.with_suffix('.meta.json'))
        (cache/'clean.jsonl').replace(args.output)


if __name__=='__main__':
    main()
