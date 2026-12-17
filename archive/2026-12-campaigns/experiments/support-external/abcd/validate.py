"""Cross-check reviewer turn IDs, compute strict-text overlaps with original action records."""
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from screen import DIGEST
import hashlib

archive = Path(sys.argv[1])
assert hashlib.sha256(archive.read_bytes()).hexdigest() == DIGEST
with gzip.open(archive, 'rt') as f:
    data = json.load(f)
corpus = {(s,r['convo_id']):r for s in ('dev','test') for r in data[s]}
here = Path(__file__).parent
records = [json.loads(l) for l in (here/'index.jsonl').read_text().splitlines()]
screen = {(r['split'],r['id']):r for r in records if r['customer_request_hits'] or r['notify_manager']}
seen = set()
counts = Counter()
for r in csv.DictReader((here/'review.tsv').open(), delimiter='\t'):
    key = r['split'], int(r['id'])
    assert key not in seen
    seen.add(key)
    n = int(r['source_turn'])
    source = next(t for t in corpus[key]['delexed'] if t['turn_count']==n)
    assert source['speaker'] == ('agent' if r['request_reading']=='agent_initiated' else 'customer')
    if r['request_reading']=='explicit_request':
        counts[r['split'],'explicit']+=1
        counts[r['split'],'explicit_with_manager_action_after']+=any(turn>n for turn in screen[key]['notify_manager'])
assert seen == set(screen)
for r in csv.DictReader((here/'states.tsv').open(), delimiter='\t'):
    key = r['split'], int(r['id'])
    a,b = int(r['not_working_turn']),int(r['working_turn'])
    assert a < b
    turns = corpus[key]['delexed']
    assert all(next(t for t in turns if t['turn_count']==n)['speaker']=='customer' for n in (a,b))
    assert next(rec for rec in records if (rec['split'],rec['id'])==key)['customer_result_hits']
    counts[r['split'],'curated_resolution_pairs']+=1
for key,count in sorted(counts.items()):
    print(*key,count)
