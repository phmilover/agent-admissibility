"""Publish manually allowlisted source spans only. No raw identifiers are exported."""
from pathlib import Path
import csv,json,random,re,sys
from screen import lookup,hashid,isshort
H=Path(__file__).parent
db=lookup(Path(sys.argv[1])); folder=H/'followup' if len(sys.argv)>2 else H
pilot=json.loads((folder/'selected.json').read_text()) if folder!=H else json.loads((H/'screened.json').read_text())['pilot']
cases={};issues=[]
for r in csv.DictReader((folder/'fragments.tsv').open(),delimiter='\t'):
    n=int(r['case']);j=int(r['turn']); original=db[pilot[n-1]['id']][j-1];text=original['utterance'].strip()
    if r['safe_excerpt']=='ALL_SHORT':
        assert isshort(text); safe=text
    else:
        bits=re.split(r'(\[[a-z]+\])',r['safe_excerpt'])
        pattern=''.join(re.escape(v.strip()).replace(r'\ ',r'\s+') if not v.startswith('[') else '.+?' for v in bits)
        match=re.search(pattern,text,re.I)
        if not match:
            issues.append((n,j));continue
        safe=r['safe_excerpt']
        if match.start():safe='[…] '+safe
        if match.end()<len(text) and text[match.end():].strip(' .!?,¿'):safe=safe+' […]'
    # Transcript projection contains only allowed short replies or checked operator-authored safe spans.
    assert not re.search(r'\d|@|https?://',safe) and not re.search(r'\b(?:hundred|thousand|eight|seven|six|five|four|three|two|nine|zero)\b',safe,re.I)
    cases.setdefault(n,[]).append(dict(turn=j,role=original['speaker_role'].lower(),text=safe))
if issues:raise ValueError(issues)
rows=[dict(id=hashid('reader-scope-bank/'+pilot[n-1]['id']),turns=ts) for n,ts in cases.items()]
assert len(rows)==len(pilot)
random.Random(335).shuffle(rows)
(folder/'blind.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
