"""Secondary paired ranking from English datetime expressions in the final utterance."""
import calendar
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from recognizers_date_time import recognize_datetime

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'balanced-grounding'
sys.path.insert(0, str(HERE.parent / 'context-audit'))
from match import present

MONTH = "|".join(calendar.month_name[1:])
ORDINAL = re.compile(r"\b(\d{1,2})(?:th|st|nd|rd)\b", re.I)


def load(path):
    return {row['id']: row for line in path.read_text().splitlines() if (row := json.loads(line))}


def decide(hits):
    return hits.index(True) if sum(hits) == 1 else None


def select(row):
    options = row['options']
    last = row['history'][-1]['content']
    previous = row['history'][-2]['content']
    is_date = 'date' in row['slot']
    pattern = r'\d{4}-\d\d-\d\d' if is_date else r'\d\d:\d\d'
    assert all(re.fullmatch(pattern, option) for option in options)
    # A proposal date is not a conversation timestamp. Use a current-date
    # anchor only if explicitly labelled with the year.
    anchors = re.findall(r"\btoday(?: is|'s date is)\s+(\d{4}-\d\d-\d\d)\b",
                         ' '.join(t['content'] for t in row['history'][:-1]), re.I)
    anchor = datetime.fromisoformat(anchors[-1]) if len(set(anchors)) == 1 else None
    extracts = recognize_datetime(last, 'en-us', reference=anchor or datetime(2001, 1, 1))
    hits = set()
    for item in extracts:
        for v in item.resolution.get('values', []):
            value = v.get('value', '')
            timex = v.get('timex', '')
            for i, opt in enumerate(options):
                if not is_date and v['type'] == 'time' and value == opt + ':00':
                    hits.add(i)
                if is_date and v['type'] == 'date':
                    explicit = re.search(MONTH, item.text, re.I)
                    if anchor or re.search(r'\b\d{4}\b', item.text):
                        if opt == value:
                            hits.add(i)
                    elif explicit and timex.startswith('XXXX-') and opt[4:] == timex[4:]:
                        hits.add(i)
    strict = next(iter(hits)) if len(hits) == 1 else None
    context = strict
    rule = 'recognizer' if strict is not None else 'abstain'
    # A bare ordinal can inherit the month of the immediately preceding offer.
    # "This month", "next week", etc. require a deictic calendar anchor.
    if is_date and not hits and not re.search(r'\b(this|next|last|today|tomorrow|yesterday)\b', last, re.I):
        months = {m.lower() for m in re.findall(MONTH, previous, re.I)}
        days = set(ORDINAL.findall(last))
        if len(months) == len(days) == 1:
            month = next(i for i, m in enumerate(calendar.month_name) if m.lower() in months)
            day = int(days.pop())
            context = decide([v.endswith(f'-{month:02d}-{day:02d}') for v in options])
            if context is not None:
                rule = 'ordinal_previous_offer_month'
    return strict, context, rule, [i.text for i in extracts], bool(anchor)


def main():
    labels = load(DATA / 'released-verdicts.jsonl')
    rows = []
    counts = defaultdict(Counter)
    for split in ('test', 'external'):
        scores = load(HERE.parent / 'turn-attribution' / f'{split}-scores.jsonl')
        for k,r in load(DATA / f'{split}-inputs.jsonl').items():
            if not (r['slot'].endswith(('date','time'))):
                continue
            label = labels[k]
            gold = label['expected_index']
            strict, context, rule, spans, anchor = select(r)
            text = r['history'][-1]['content']
            lexical = decide([present(option,text,True) for option in r['options']])
            union = context if lexical is None else lexical if context in (lexical,None) else None
            delta = [z['delta_last'] for z in scores[k]['candidate_scores']]
            attribution = decide([v > delta[1-i] for i,v in enumerate(delta)])
            methods = dict(lexical=lexical, parser=strict, contextual=context, union=union, attribution=attribution)
            field = 'date' if 'date' in r['slot'] else 'time'
            group = '/'.join([split,label['kind'],field])
            for method,index in methods.items():
                counts[group][f'{method}_' + ('abstain' if index is None else 'ok' if index == gold else 'wrong')] += 1
            rows.append(dict(id=k, group=group, text=text, previous=r['history'][-2]['content'],
                             options=r['options'], gold=gold, spans=spans, anchor=anchor, rule=rule, **methods))
    (HERE/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (HERE/'summary.json').write_text(json.dumps(counts,indent=2,sort_keys=True)+'\n')


if __name__ == '__main__':
    main()
