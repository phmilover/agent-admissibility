"""Audit original ABCD dev/test without exporting any utterances or action arguments."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

DIGEST = '2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15'
REQUEST = re.compile(
    r'\b(?:supervisors?|managers?|management|boss|human|representative|escalat\w*|'
    r'(?:someone|anyone|somebody|some one|anybody) (?:else|other|higher)|higher[ -]ups?|'
    r'superiors?|manger|real person|live agent|callback|call me back|transfer me|'
    r'connect me|speak to someone|call me|call back)\b', re.I)
RESULT = re.compile(r"\b(it worked|that worked|it works now|working now|now it works|"
                    r"still (?:doesn.t|isn.t) work|able to (?:log|sign) in now|"
                    r"i (?:can|could) (?:log|sign) in now)\b", re.I)

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('ABCD archive version mismatch')
    with gzip.open(args.archive, 'rt') as stream:
        corpus = json.load(stream)
    args.out.mkdir(exist_ok=True, parents=True)
    records, summaries = [], {}
    for split in ('dev', 'test'):
        count = Counter()
        for row in corpus[split]:
            assert set(row) == {'convo_id','scenario','original','delexed'}
            assert set(row['scenario']) == {'personal','order','product','flow','subflow'}
            turns = row['delexed']
            request, outcome, notify, manager = [], [], [], []
            for t in turns:
                assert set(t) == {'speaker','text','turn_count','targets','candidates'}
                n = t['turn_count']
                if t['speaker'] == 'customer':
                    count['customer_turns'] += 1
                    if REQUEST.search(t['text']):
                        request.append(n)
                    if RESULT.search(t['text']):
                        outcome.append(n)
                elif t['speaker'] == 'action' and t['targets'][2] == 'notify-team':
                    notify.append(n)
                    if t['targets'][3] == ['manager']:
                        manager.append(n)
            count.update({'dialogs':1, 'turns':len(turns), 'request_screen':bool(request),
                          'result_screen':bool(outcome), 'both_screens':bool(outcome and request),
                          'notify_events':len(notify), 'notify_dialogues':bool(notify),
                          'manager_events':len(manager), 'manager_dialogues':bool(manager),
                          'request_or_manager':bool(request or manager)})
            records.append(dict(split=split, id=row['convo_id'], turns=len(turns),
                                customer_request_hits=request, customer_result_hits=outcome,
                                notify_team=notify, notify_manager=manager))
        summaries[split] = count
    with (args.out/'index.jsonl').open('w') as stream:
        for record in records:
            print(json.dumps(record, separators=(',',':')), file=stream)
    dump(args.out/'counts.json', summaries)

if __name__ == '__main__':
    main()
