"""Generate blind interventions locally and evaluate native class flips without gold."""
import argparse
from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path

FIELDS = ('resolution', 'handoff')
ABSENT = {'resolution': 'not_stated', 'handoff': 'none'}
MASK = '[Turn content omitted.]'


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def key(rows, *columns):
    mapping = {tuple(row[c] for c in columns): row for row in rows}
    if len(mapping) != len(rows):
        raise ValueError(f'duplicate key: {columns}')
    return mapping


def write(path, rows):
    part = path.with_suffix(path.suffix + '.part')
    part.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    part.replace(path)


def control(turns, source):
    others = [i for i,t in enumerate(turns,1) if i!=source and t['role']=='customer']
    if not others:
        return None
    size = len(turns[source-1]['text'])
    return min(others, key=lambda i:(abs(len(turns[i-1]['text'])-size),abs(i-source),i))


def intervention(turns, selected, keep):
    return [dict(role=t['role'], text=t['text'] if ((i==selected)==keep) else MASK)
            for i,t in enumerate(turns,1)]


def prepare(histories, native):
    full = key(native, 'id', 'mode')
    if set(full) != {(h['id'],m) for h in histories for m in ('A','B')}:
        raise ValueError('incomplete or unexpected native IDs/modes')
    local, blind = [], {}
    for h in histories:
        turns = h['turns']
        if any(set(t)!={'role','text'} or t['role'] not in {'customer','support_agent'} or t['text']==MASK for t in turns):
            raise ValueError('turn schema or marker collision')
        a,b = (full[h['id'],m] for m in ('A','B'))
        for field in FIELDS:
            row = dict(id=h['id'], field=field, a_status=a['status'], b_status=b['status'])
            local.append(row)
            if a['status']!='ok' or b['status']!='ok':
                row['reason']='full_error'
                continue
            row.update(a=a['prediction'][field], b=b['prediction'][field])
            source=b['prediction'][field+'_turn']
            if row['b'] in {ABSENT[field],'ambiguous'}:
                row['reason']='default_b'
            elif source is None:
                row['reason']='missing_source'
            elif type(source) is not int or not 1<=source<=len(turns):
                row['reason']='invalid_index'
            elif turns[source-1]['role']!='customer':
                row['reason']='noncustomer_source'
            else:
                other=control(turns,source)
                if other is None:
                    row['reason']='single_customer'
                    continue
                row.update(reason='eligible',source=source,control=other,variants={})
                for name,position in [('source',source),('control',other)]:
                    for keep in (False,True):
                        new=intervention(turns,position,keep)
                        text=json.dumps(new, ensure_ascii=False, sort_keys=True, separators=(',',':'))
                        uid=hashlib.sha256(text.encode()).hexdigest()
                        blind[uid]=dict(id=uid,turns=new)
                        row['variants'][('keep_' if keep else 'drop_')+name]=uid
    return local,[blind[k] for k in sorted(blind)]


def compare(x,y):
    wins=sum(a and not b for a,b in zip(x,y))
    losses=sum(b and not a for a,b in zip(x,y))
    n=wins+losses
    return dict(n=len(x),source=sum(x),control=sum(y),wins=wins,losses=losses,
                tied=len(x)-n,difference=(wins-losses)/len(x) if x else None,
                p=sum(comb(n,k) for k in range(wins,n+1))/2**n if n else 1.0)


def score(local, native):
    outputs=key(native,'id','mode')
    required={(v,'A') for r in local if 'variants' in r for v in r['variants'].values()}
    if set(outputs)!=required:
        raise ValueError('incomplete or unexpected intervention result IDs')
    summaries={}
    for field in FIELDS:
        rows=[r for r in local if r['field']==field]
        item={'reason_counts':dict(Counter(r['reason'] for r in rows))}
        for match in (True,False):
            group=[r for r in rows if r['reason']=='eligible' and (r['a']==r['b'])==match]
            good=[]
            transitions=Counter()
            for r in group:
                obs={n:outputs[i,'A'] for n,i in r['variants'].items()}
                if any(o['status']!='ok' for o in obs.values()):
                    continue
                labels={n:o['prediction'][field] for n,o in obs.items()}
                for n,label in labels.items():
                    transitions[n+'/'+r['a']+'->'+label]+=1
                good.append((r['a'],labels))
            effects={}
            for op in ('keep','drop'):
                arrays=[[((labels[op+'_'+kind]==original)==(op=='keep')) for original,labels in good]
                        for kind in ('source','control')]
                effects[op]=compare(*arrays)
            coverage=len(good)/len(group) if group else 0
            verdict='descriptive'
            if match:
                if len(good)<20 or coverage<0.95:
                    verdict='insufficient'
                else:
                    verdict='supported' if all(e['difference']>=.1 and e['p']<=.025 for e in effects.values()) else 'not_supported'
            item['same' if match else 'different']=dict(eligible=len(group),complete=len(good),
                coverage=coverage, classes=dict(Counter(r['a'] for r in group)), transitions=dict(transitions),
                effects=effects, verdict=verdict)
        summaries[field]=item
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest='command',required=True)
    for name,args in [('prepare',('histories','native','out')),('score',('mapping','native','out'))]:
        sub=cmd.add_parser(name)
        for arg in args:
            sub.add_argument(arg,type=Path)
    a=parser.parse_args()
    if a.command=='prepare':
        a.out.mkdir(parents=True,exist_ok=True)
        local,blind=prepare(read(a.histories),read(a.native))
        write(a.out/'local.jsonl',local)
        write(a.out/'blind.jsonl',blind)
    else:
        metrics=score(read(a.mapping),read(a.native))
        tmp=a.out.with_suffix('.part')
        tmp.write_text(json.dumps(metrics,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
        tmp.replace(a.out)


if __name__=='__main__':
    main()
