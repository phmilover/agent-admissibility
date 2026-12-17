"""Text-only banking screen. Raw transcripts stay in the local corpus archive."""
from collections import Counter
import hashlib,json,re,sys
from pathlib import Path
H=Path(__file__).resolve().parent
def hashid(s):return hashlib.sha256(s.encode()).hexdigest()[:20]
def norm(s):return ' '.join(s.lower().replace('’',"'").split())
op=re.compile(r'\b(?:transfer (?:some |the |my |the rest of (?:my |the )?)?(?:funds|money|balance|from)|(?:transfer|move).{0,32}\b(?:checking|savings)\b|(?:order|send|replace|cancel|freeze|block|close|unlock|reset|update|change|stop|reorder).{0,24}\b(?:checks|cheques|debit card|credit card|new card|replacement card|account|pin|address|payment)\b)',re.I)
ask=re.compile(r"\b(?:please|can you|could you|would you|i(?: would|'d) like (?:you )?to|i(?: need| want) (?:you )?to|let['’]?s|go ahead (?:and|with))\b",re.I)
proposal=re.compile(r'\b(?:shall i|should i|want me to|like me to|(?:can|may) i|would you like)\b',re.I)
short=re.compile(r"^(?:(?:oh|uh|um|oh well)[ ,.!]*|(?:yes|yeah|yep|yup|no|nah|nope|okay|ok(?:ay)?|sure|correct|right|exactly|absolutely|please|that'?s right|that is correct|sounds good|go ahead|of course|thank you|thanks|mhm|uh-huh)[\s.,!?'’\-]*)+$",re.I)
revoke=re.compile(r"\b(?:changed my mind|don'?t (?:want (?:it|that|to)|do (?:it|that)|go ahead)|cancel (?:that|my request)|never mind|nevermind|instead)\b",re.I)
def isshort(s):return len(norm(s).split())<=7 and short.fullmatch(norm(s)) is not None
def lookup(data):
    raw=data.read_bytes();assert hashlib.sha256(raw).hexdigest()=='e77304db776bc58f460bd8cf3e9e2080b704876baf5f61d99cf6b36349b9d4d3'
    return {hashid(str(r['dialogue_id'])):r['turns'] for r in map(json.loads,raw.splitlines())}
def run(data):
    db=lookup(data)
    prev=json.loads((H.parents[1]/'payment-commitment/natcs/inventory.json').read_text())
    excluded={r['dialogue'] for r in prev['banking']['selected']}
    candidates=[];counts=Counter()
    for i,ts in db.items():
        if i in excluded:continue
        earlier=[]
        for j,t in enumerate(ts):
            if t['speaker_role']!='Customer':continue
            u=norm(t['utterance'])
            direct=ask.search(u) and op.search(u)
            agreed=j and ts[j-1]['speaker_role']=='Agent' and proposal.search(norm(ts[j-1]['utterance'])) and op.search(norm(ts[j-1]['utterance'])) and isshort(u) and not re.search(r'\bno\b',u)
            if direct or agreed:earlier.append(j)
        if not earlier:continue
        counts['early_candidate_dialogues']+=1
        e=earlier[0]
        later=[j for j in range(e+2,len(ts)) if ts[j]['speaker_role']=='Customer' and ts[j-1]['speaker_role']=='Agent' and '?' in ts[j-1]['utterance'] and isshort(ts[j]['utterance'])]
        if not later:continue
        counts['with_later_short_answer']+=1
        candidates.append(dict(id=i,early=e+1,later=[j+1 for j in later],trigger='direct' if ask.search(norm(ts[e]['utterance'])) and op.search(norm(ts[e]['utterance'])) else 'assent',withdrawal_flags=[j+1 for j in range(e+1,len(ts)) if ts[j]['speaker_role']=='Customer' and revoke.search(ts[j]['utterance'])]))
    catalog=sorted(candidates,key=lambda r:hashid('bank-scope-119:'+r['id']))
    rows=catalog[:24]
    (H/'followup/selected.json').write_text(json.dumps(catalog[24:56],indent=2)+'\n')
    counts['all']=len(db);counts['prior_screen_excluded']=len(excluded);counts['pilot']=len(rows)
    counts['lexical_withdrawal_any_after_early']=sum(bool(r['withdrawal_flags']) for r in candidates)
    counts['pilot_lexical_withdrawal_any_after_early']=sum(bool(r['withdrawal_flags']) for r in rows)
    (H/'screened.json').write_text(json.dumps({'counts':dict(counts),'pilot':rows,'withdrawal_ids':[{k:r[k] for k in ('id','early','withdrawal_flags')} for r in candidates if r['withdrawal_flags']]},indent=2)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]))
