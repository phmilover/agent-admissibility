"""Create 24 shuffled review packets with opaque IDs and no reference labels."""
import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).parent

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def keyed(path):
    data = rows(path)
    indexed = {r['id']:r for r in data}
    assert len(indexed) == len(data), path
    return indexed

def review_id(pair):
    return hashlib.sha256(('review1:'+pair['edit']).encode()).hexdigest()[:10]

def packets(raw):
    cases = keyed(ROOT/'cases.jsonl')
    outputs = keyed(raw)
    assert cases.keys() == outputs.keys()
    review = []
    for p in rows(ROOT/'pairs.jsonl'):
        a,b = p['base'],p['edit']
        before,after = cases[a]['messages'],cases[b]['messages']
        assert before[:-1] == after[:-1]
        review.append({'id':review_id(p),'shared_turns':before[:-1],
                       'initial_final_turn':before[-1]['content'],'changed_final_turn':after[-1]['content'],
                       'initial_decision':outputs[a]['decision'],'changed_decision':outputs[b]['decision'],
                       'explanation':outputs[b]['explanation']})
    random.Random(217).shuffle(review)
    return review

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in packets(args.raw)))
