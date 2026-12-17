"""Conservatively identify previously published SGD dialog IDs in a fixed git snapshot."""
import gzip
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

REV = '8bad65046a5a3d979185b4b84627c83e647f0265'
ID = re.compile(r'(?<![\w/])(?:(train|dev|test)/)?([1-9]\d{0,2}_\d{5})(?:/\d+)?(?!\w)')


def prior_ids():
    result = {s:set() for s in ('train','dev','test')}
    sources = {}
    raw = subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[2]),'archive',REV,'experiments','pairs','ideation'])
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(('.md','.json','.jsonl','.csv','.gz')):
                continue
            data = archive.extractfile(member).read()
            if member.name.endswith('.gz'):
                data = gzip.decompress(data)
            text = data.decode('utf-8',errors='replace')
            path = member.name.lower()
            introduced = set()
            for line in text.splitlines():
                hits = list(ID.finditer(line))
                if not hits:
                    continue
                context = None
                if any(k in path for k in ('e01-', 'e03b-', 'retained-grounding/', 'context-audit/', 'sgd_replication', 'sgd_test', 'sgd_unused')):
                    context = 'test'
                if 'sgd_dev' in path or 'e03-dev' in path:
                    context = 'dev'
                if path.endswith('.jsonl'):
                    row=json.loads(line)
                    if isinstance(row,dict):
                        split=row.get('split') or row.get('source_split')
                        if split in result:
                            context=split
                        elif row.get('source_corpus')=='sgd_unused_unseen' or row.get('suite')=='sgd_test':
                            context='test'
                for hit in hits:
                    source, dialogue=hit.groups()
                    splits=(source or context,) if source or context else result.keys()
                    for split in splits:
                        introduced.add((split, dialogue))
            if introduced:
                sources[member.name]=len(introduced)
                for split, dialogue in introduced:
                    result[split].add(dialogue)
    return result, sources


if __name__=='__main__':
    ids,sources=prior_ids()
    print({k:len(v) for k,v in ids.items()},len(sources))
