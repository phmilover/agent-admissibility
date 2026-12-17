"""Locate candidate ABCD dialogues with lexical evidence of revision."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

PATTERN = re.compile(
    r"\b(i (?:actually |really )?(?:meant|mean to say|changed my mind)|"
    r"chang(?:e|ed) my mind|on second thought|actually i (?:do |don't |would |want|need)|"
    r"never\s?mind|sorry.{0,12}wrong|mistyp(?:e|ed)|typo|instead of|"
    r"i(?:'d| would) (?:rather|prefer)|no[, ]+i (?:meant|want|need)|"
    r"(?:wait|sorry)[, ]+(?:actually|i want|i mean|can you|don.t)|"
    r"(?:don.t|do not) (?:cancel|refund|return|send|change|order)|"
    r"i(?:'ll| will) keep (?:it|the)|wrong (?:one|number|name|size|colou?r|address|id))\b", re.I)


def screen(archive, split):
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == '2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15'
    with gzip.open(archive, 'rt') as f:
        dialogues = json.load(f)[split]
    for dialogue in sorted(dialogues, key=lambda x:x['convo_id']):
        turns = dialogue['delexed']
        hits = [t['turn_count'] for t in turns if t['speaker']=='customer' and t['turn_count']>2 and PATTERN.search(t['text'])]
        if hits:
            yield dialogue['convo_id'], hits, turns


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('split', choices=['dev','test'])
    args = parser.parse_args()
    for dialogue, hits, turns in screen(args.archive,args.split):
        print(dialogue, ','.join(map(str,hits)))
