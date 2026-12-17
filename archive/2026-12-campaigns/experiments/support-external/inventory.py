"""Counts only. No raw text or profiles are written. Requires PyYAML."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

import yaml

REV = '21e6de6be58c4aac9f5a2f6143f48958325c90df'
BEFORE_MIGRATION = '68f356b72be3b4fc7867dfad889789775f30b12e'
HF = 'e3b2b9074db1ec6b1be6c7f894deb6f6588de15f'
SOURCE = 'https://huggingface.co/datasets/Jurgen1161/synthetic-b2b-saas-support-dialogues-sample/resolve/' + HF + '/sample.jsonl'
SHA = '19a42b2b339da88813fa2b593192b8890db6f2020dcab7e34ba3c2f336f40365'
# Manual screen of the first 24, in release order. R is first-contact practical resolution;
# E refers to an unconditional engineering referral, distinct from transfer to a live agent.
SCREEN = {
    'first_contact_only': '0062 0391 0135 0392 0496 0048 0314 0017 0049 0127 0322',
    'open_engineering_referral': '0014 0150 0122 0057 0471 0015',
    'resolved_and_engineering_referral': '0357',
    'uncertain_or_not_verified': '0340 0075 0291 0228 0121 0270',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('platform', type=Path)
    parser.add_argument('--sample', type=Path)
    args = parser.parse_args()
    for region in ('ar_sa', 'ar_eg', 'ar_en_sa'):
        old = region != 'ar_en_sa'
        path = 'eval/datasets_packs/bitbank_' + region + ('/goldens.yaml' if old else '/language_switch/goldens.yaml')
        blob = subprocess.check_output(['git', '-C', str(args.platform), 'show', (BEFORE_MIGRATION if old else REV) + ':' + path])
        scenes = yaml.safe_load(blob)['cases']
        print(region, len(scenes), dict(Counter(r['additional_metadata'].get('expected_terminal','unspecified') for r in scenes)))
    blob = args.sample.read_bytes() if args.sample else urlopen(SOURCE, timeout=30).read()
    assert hashlib.sha256(blob).hexdigest() == SHA
    rows = [json.loads(line) for line in blob.splitlines()]
    assert len({r['id'] for r in rows}) == len(rows) == 100
    print('distinct_topic_strings',len({r['topic']['topic'].casefold() for r in rows}))
    print('publisher labels',Counter((r['response']['metadata']['resolution_status'],r['response']['metadata']['escalation_needed']) for r in rows))
    reviewed=[i for ids in SCREEN.values() for i in ids.split()]
    assert len(reviewed)==len(set(reviewed))==24 and set(reviewed)=={r['id'][4:] for r in rows[:24]}
    print('first 24 screen', {k:len(v.split()) for k,v in SCREEN.items()})


if __name__ == '__main__':
    main()
