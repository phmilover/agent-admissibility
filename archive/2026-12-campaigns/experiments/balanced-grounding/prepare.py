"""Build blinded slot checks from a verified official SGD checkout and historical ledger."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

from history_ids import REV as HISTORY_REV, prior_ids

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'transfer'))
from sgd import REV, candidates


def key(text):
    return hashlib.sha256(('balanced-grounding-1|'+text).encode()).hexdigest()


def norm(text):
    return ''.join(ch for ch in unicodedata.normalize('NFKC',text).casefold() if ch.isalnum())


def observed_call(turns, idx, service, method, slot, target):
    for t in turns[idx+1:]:
        for f in t['frames']:
            if f['service'] != service:
                continue
            if t['speaker']=='USER' and any(a['act']=='INFORM' and a['slot']==slot and
                    a['canonical_values'] != [target] for a in f['actions']):
                return False
            call=f.get('service_call')
            if call and call['method']==method:
                return call['parameters'].get(slot)==target
    return False


def pool(cache, split, names, expected, historical):
    counts=Counter()
    out=[]
    for name in names:
        data=(cache/name).read_bytes()
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==expected[split+'/'+name]
        for d in json.loads(data):
            counts['source_dialogues']+=1
            if d['dialogue_id'] in historical[split]:
                counts['historical_or_ambiguous_prior_id']+=1
                continue
            for r in candidates(d,name):
                idx=int(r['id'].split('/')[-1]); turns=d['turns']; current=turns[idx]['frames'][0]; service=r['service']
                previous=next(f for f in turns[idx-1]['frames'] if f['service']==service)
                src=defaultdict(list)
                for a in previous['actions']:
                    if a['act']=='CONFIRM':
                        src[a['slot']].append(a['canonical_values'])
                amendment=r['gold']=='hold'
                if amendment and len(r['changed'])!=1:
                    counts['multislot_correction_turn']+=1
                    continue
                method=r['call']['name']
                for slot in (r['changed'] if amendment else src):
                    values=src[slot]
                    if len(values)!=1 or len(values[0])!=1:
                        counts['ambiguous_confirmed_slot']+=1
                        continue
                    original=values[0][0]
                    target=original
                    if amendment:
                        updated=[a['canonical_values'] for a in current['actions'] if a['act']=='INFORM' and a['slot']==slot]
                        if len(updated)!=1 or len(updated[0])!=1:
                            counts['ambiguous_updated_slot']+=1
                            continue
                        target=updated[0][0]
                    if not all(isinstance(s,str) and 0<len(s)<=80 and norm(s) for s in (original,target)):
                        counts['invalid_literal']+=1
                        continue
                    if amendment and norm(target)==norm(original):
                        counts['same_normalized_value']+=1
                        continue
                    if not observed_call(turns,idx,service,method,slot,target):
                        counts['no_supporting_native_call_or_intervening_change']+=1
                        continue
                    out.append(dict(source=split,dialogue=d['dialogue_id'],turn=idx,
                                    id=f'{split}/{r["id"]}/{slot}',service=service,call=method,slot=slot,
                                    kind='correction' if amendment else 'affirmation',original=original,
                                    current=target,history=r['history']))
    counts['verified_slot_rows']=len(out)
    return sorted(out,key=lambda r:key(r['id'])),dict(counts)


def group(r):
    return r['service'],r['call'],r['slot']


def sample(rows):
    affirm=defaultdict(list); changes=defaultdict(list)
    for r in rows:
        (changes if r['kind']=='correction' else affirm)[group(r)].append(r)
    used=set()
    selected=[]
    def add(r, wrong, donor):
        used.add((r['source'],r['dialogue']))
        selected.append(dict(r,wrong=wrong,foil_source=donor))
    def available(r):
        return (r['source'],r['dialogue']) not in used
    def foil(aff,change):
        return next((v for v in [change['original'],change['current']] if norm(v)!=norm(aff['current'])),None)
    for change in (r for r in rows if r['kind']=='correction'):
        if not available(change):
            continue
        mate=next((r for r in affirm[group(change)] if r['dialogue']!=change['dialogue'] and available(r)
                   and foil(r,change) is not None), None)
        if mate is None:
            continue
        add(change,change['original'],None)
        add(mate,foil(mate,change),change['id'])
        if len(selected)==320:
            break
    supported={group(r) for r in selected if r['kind']=='correction'}
    affirm_total=sum(r['kind']=='affirmation' for r in selected)
    for r in rows:
        if affirm_total==160:
            break
        if r['kind']!='affirmation' or not available(r) or group(r) not in supported:
            continue
        donor=next((c for c in changes[group(r)] if c['dialogue']!=r['dialogue'] and foil(r,c) is not None),None)
        if donor:
            add(r,foil(r,donor),donor['id'])
            affirm_total+=1
    return selected


def export(rows,label,out,vault):
    gold=[]; inputs=[]
    for kind in ['affirmation','correction']:
        bucket=sorted([r for r in rows if r['kind']==kind],key=lambda r:key('partition|'+r['id']))
        for i,r in enumerate(bucket):
            public_id=key('blind|'+r['id'])[:20]
            options=sorted((r['current'],r['wrong']),key=lambda v:key(public_id+'|'+v))
            part=label if label!='dev' else ('fit' if i < len(bucket)*0.625 else 'calibration')
            inputs.append(dict(id=public_id,history=r['history'],operation=r['call'],slot=r['slot'],options=options))
            gold.append(dict(id=public_id,partition=part,source=r['source'],dialogue=r['dialogue'],turn=r['turn'],
                             service=r['service'],slot=r['slot'],operation=r['call'],kind=kind,
                             expected_index=options.index(r['current']),foil_source=r['foil_source']))
    def write(path,records):
        serialized=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in sorted(records,key=lambda r:r['id']))
        path.write_text(serialized)
        return hashlib.sha256(serialized.encode()).hexdigest()
    a=write(out/(label+'-inputs.jsonl'),inputs)
    key_path=(out if label=='dev' else vault)/(label+'-key.jsonl')
    b=write(key_path,gold)
    if label!='dev':
        key_path.chmod(0o600)
    return {'events':len(rows),'kinds':dict(Counter(r['kind'] for r in gold)),
            'partitions':dict(Counter(r['partition'] for r in gold)),
            'services':len({r['service'] for r in gold}), 'inputs_sha256':a,'key_sha256':b}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['train','test','tree','vault','out']:p.add_argument('--'+name,required=True,type=Path)
    args=p.parse_args()
    args.vault.mkdir(mode=0o700,parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    tree=json.loads(args.tree.read_text())
    assert tree['sha']==REV
    expected={f['path']:f['sha'] for f in tree['tree']}
    names=[f'dialogues_{n:03}.json' for n in range(1,128) if (n-1)%3 and (n-1)%4]
    reserve=names[2::3]
    fit_names=[n for n in names if n not in reserve]
    historical,sources=prior_ids()
    summary={'source_rev':REV,'history_rev':HISTORY_REV,'prior_files':len(sources),'prior_exclusions':{k:len(v) for k,v in historical.items()},
             'source_files':{},'pool':{},'screened_counts':{}}
    def prep(name,cache,split,names):
        options, counts=pool(cache,split,names,expected,historical)
        selected=sample(options)
        summary['source_files'][name]=names
        summary['pool'][name]=counts
        summary['screened_counts'][name]=dict(Counter(r['kind'] for r in selected))
        return selected
    dev=prep('development',args.train,'train',fit_names)
    official=prep('official_test',args.test,'test',[f'dialogues_{n:03}.json' for n in range(1,35)])
    ck=Counter(r['kind'] for r in official)
    if ck['correction']>=24 and ck['affirmation']>=100:
        test=official; summary['test_source']='official_test'
    else:
        test=prep('train_reserve',args.train,'train',reserve);summary['test_source']='train_reserve'
    ids=lambda rr:{(r['source'],r['dialogue']) for r in rr}
    assert ids(dev).isdisjoint(ids(test)) and len(ids(dev))==len(dev) and len(ids(test))==len(test)
    summary['dev']=export(dev,'dev',args.out,args.vault)
    summary['test']=export(test,'test',args.out,args.vault)
    if summary['test_source']=='train_reserve':
        summary['official_external']=export(official,'external',args.out,args.vault)
    (args.out/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary['screened_counts'],summary['test_source'])
