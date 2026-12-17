from collections import Counter
import csv,hashlib,json,re
from pathlib import Path
H=Path(__file__).parent
A=Path.home()/'bm-work/sites/admissibility-taskmaster-repairs-20261203/woz-dialogs.json'
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
raw=A.read_bytes();assert hashlib.sha256(raw).hexdigest()=='cd3bc4e968487315d412c044d30af2bf0a4b33c3ef8b74c589f1e1fa832bf72f'
db=json.loads(raw);old={r['id_prefix'] for r in csv.DictReader((H.parent/'review.tsv').open(),delimiter='\t')};assert len(old)==18
hold=re.compile(r'\b(?:stick with|keep (?:it|the|my)|stay with|original (?:time|one|order)|no[, .]+(?:i said|i want|i meant)|i said|no,? not|rather keep)',re.I)
change=re.compile(r'\b(?:instead|actually|make (?:it|that)|i meant|change (?:it|that|my|the)|rather|on second thought|sold out|unavailable|not available|no longer available|only .{0,30}available)',re.I)
fields=re.compile(r'^(movie_ticket\.(?:time\.start|num\.tickets)|restaurant_reservation\.(?:time\.reservation|num\.guests)|auto_repair\.time\.appt|uber_lyft\.(?:time\.(?:pickup|dropoff)|num\.people)|coffee_ordering\.num\.drink)(?:\.(?:reject|accept))?$')
seen=set();sets=[[],[]];history={};stats=Counter()
for d in db:
 i=d['conversation_id'];ts=d['utterances'];fingerprint=digest(json.dumps([(u['speaker'],u['text']) for u in ts]))
 if i[4:12] in old:seen.add(fingerprint);stats['old']+=1
for d in db:
 i=d['conversation_id'];ts=d['utterances'];fingerprint=digest(json.dumps([(u['speaker'],u['text']) for u in ts]))
 if i[4:12] in old:continue
 if fingerprint in seen:stats['duplicate']+=1;continue
 seen.add(fingerprint)
 slots={}
 for j,t in enumerate(ts):
  for seg in t.get('segments',[]):
   for a in seg['annotations']:
    match=fields.fullmatch(a['name'])
    if match:slots.setdefault(match[1],[]).append((j,t['speaker'],seg['text'].lower()))
 eligible=sorted(k for k,vals in slots.items() if len({s for _,_,s in vals})>=2 and any(role=='USER' for _,role,_ in vals))
 if not eligible:stats['no_slot']+=1;continue
 hit=any(j>0 and t['speaker']=='USER' and hold.search(t['text']) for j,t in enumerate(ts))
 possible=any(j>0 and change.search(t['text']) for j,t in enumerate(ts))
 if not hit and not possible:stats['no_cue']+=1;continue
 tier=0 if hit else 1;sets[tier].append((digest('taskmaster-transfer-fresh-21/'+i),i,eligible))
for s in sets:s.sort()
q=[]
for n in range(max(map(len,sets))):
 for z,s in enumerate(sets):
  if n<len(s):
   h,i,slots=s[n];q.append(dict(rank=len(q)+1,id=i[4:12],stratum=['retain','change'][z],rank_sha=h,slots=slots))
(H/'queue.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in q))
print(len(db),dict(stats),'strata',*map(len,sets))
