"""Public roleplays only. Persist counts and anonymized pointers, never utterances or values."""
from collections import Counter,defaultdict
import csv,hashlib,io,json,re,urllib.request
from pathlib import Path
H=Path(__file__).parent
A=Path.home()/'bm-work/sites/admissibility-natcs-20261203'
REV='baa30639c4b271f394b81443c842193407cdf26d'
remote='https://raw.githubusercontent.com/awslabs/multi-domain-goal-oriented-dialogues-dataset/'+REV+'/data/paper_splits/splits_annotated_at_turn_level/finance/'
money=re.compile(r'\b(?:hundred|thousand|million|dollars?)\b|\$|\b[0-9][0-9,.]{2,}\b',re.I)
income=re.compile(r'\b(?:income|salary|earn|earnings|paycheck)\b',re.I)
loan=re.compile(r'\b(?:loan|borrow|mortgage)\b',re.I)
repair=re.compile(r'\b(?:instead|rather|actually|make it|i meant|correct that|changed my mind|change (?:it|that|the amount)|sorry|no[, ]+i)\b',re.I)
def opaque(s):return hashlib.sha256(str(s).encode()).hexdigest()[:16]
def fetch():
    out={}
    for part in ['train','dev','test']:
        data=urllib.request.urlopen(remote+part+'.tsv',timeout=30).read();reader=list(csv.DictReader(io.StringIO(data.decode()),delimiter='\t'));labels=Counter();role_sets=defaultdict(set)
        for r in reader:
            for slot in ['charge_amount','transferamount']:
                if slot in r['slot-labels']:role_sets[r['conversationId']].add(slot)
            for tag in re.split(r'\s+',r['slot-labels']):
                tag=tag.strip("[],'\"");tag=re.sub('^[BI]-','',tag)
                if tag and tag!='O':labels[tag]+=1
        out[part]=dict(n=len(reader),dialogues=len({r['conversationId'] for r in reader}),tags=sorted(labels),both_distinct_roles=[opaque(i) for i,roles in role_sets.items() if len(roles)==2],sha=hashlib.sha256(data).hexdigest())
    return out
def scan(name):
    path=A/(name+'.jsonl');rs=list(map(json.loads,path.read_bytes().splitlines()));stats=Counter();ret=[]
    for r in rs:
        ts=r['turns'];txt=' '.join(t['utterance'] for t in ts);stats['all']+=1
        if not (income.search(txt) and loan.search(txt)):continue
        stats['income_and_loan_terms']+=1
        hits={}
        for label,pat in [('income',income),('loan',loan)]:
            candidates=[]
            for j,t in enumerate(ts):
                if t['speaker_role'].lower()!='customer' or not money.search(t['utterance']):continue
                ctx=' '.join(x['utterance'] for x in ts[max(0,j-1):j+1])
                if pat.search(ctx):candidates.append(j+1)
            hits[label]=candidates
        if not (hits['income'] and hits['loan']):continue
        stats['two_nearby_role_numeric_hits']+=1
        corrections=[j+1 for j,t in enumerate(ts) if t['speaker_role'].lower()=='customer' and repair.search(t['utterance']) and money.search(t['utterance'])]
        if corrections:stats['plus_potential_numeric_correction']+=1
        ret.append(dict(archive=name,id=opaque(r['dialogue_id']),**hits,possible_correction=corrections))
    return dict(counts=stats,sha=hashlib.sha256(path.read_bytes()).hexdigest()),ret
if __name__=='__main__':
    a=[];s={}
    for name in ['banking','finance']:
        s[name],xs=scan(name);a+=xs
    s['multidogo']=fetch()
    (H/'inventory.json').write_text(json.dumps(s,indent=2)+'\n')
    (H/'candidates.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in a))
    for k in ['banking','finance']:print(k,s[k]['counts'])
    print('tags',str(s['multidogo']['test']['tags'])[:1500])
