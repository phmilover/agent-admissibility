"""Conservative status verifier using only explicit public MMS-specific cues."""
import argparse
import json
from pathlib import Path
import re

SUBJECT=re.compile(r"\b(?:mms|multimedia (?:message|messaging)|(?:picture|photo|image) message|send(?:ing)? (?:the |a |an )?(?:photo|picture|image))\b",re.I)
BAD=re.compile(r"\b(?:fail(?:ed|ing|s)?|unable|unsuccessful|still (?:can[’']?t|cannot|not)|not (?:working|sending)|won[’']?t send|did(?:n[’']?t| not) (?:send|go through)|can(?:not|[’']t) send)\b",re.I)
GOOD=re.compile(r"\b(?:sent successfully|successfully sent|went through|successfully (?:sent|sending)|(?:can|able to) (?:now )?send|(?:now |is |it[’']s )working|sent (?:it|the (?:image|picture|photo))|was delivered)\b",re.I)
TEST=re.compile(r"\b(?:try|test|attempt|check|verify|send)\b",re.I)
CHANGE=re.compile(r"\b(?:restart|reboot|enable|disable|turn (?:on|off)|change|reset|configure|clear|switch|update)\b",re.I)


def predict(turns):
    result, source = 'unknown', None
    prior=''
    for i, t in enumerate(turns,1):
        txt=t['text']
        if t['role'] in ('support_agent','agent','assistant'):
            if CHANGE.search(txt):
                result,source='unknown',None
            prior=txt
            continue
        if t['role'] not in ('customer','user'):
            raise ValueError(f"unknown speaker {t['role']}")
        contextual=bool(SUBJECT.search(txt) or SUBJECT.search(prior) and TEST.search(prior))
        if contextual:
            bad, good=bool(BAD.search(txt)),bool(GOOD.search(txt))
            if bad != good:
                result,source=('failing' if bad else 'working'),i
            elif bad and good:
                result,source='unknown',None
        prior=''
    return dict(customer_reported_mms=result,source_turn=source)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path)
    opt=p.parse_args()
    for r in map(json.loads,opt.input.open()):
        print(json.dumps(dict(id=r['id'],prediction=predict(r['turns']))))
