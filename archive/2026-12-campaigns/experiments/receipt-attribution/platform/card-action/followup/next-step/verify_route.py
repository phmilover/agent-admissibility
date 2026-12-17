"""Inject the only classified client-step candidate into the real terminal recovery path."""
import asyncio,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'graph'))
import replay_graph as graph
def read(p):return [json.loads(l)for l in p.read_bytes().splitlines()]
async def main():
    route,=[r for r in read(HERE/'judgments.jsonl') if r['consensus']['client_step']]
    first=next(r for r in read(graph.ARC/'public.jsonl') if r['id']==route['case'])
    case=next(r for r in read(BASE.parent/'blind.jsonl') if r['id']==route['case'])
    out=Path.home()/'bm-work/sites/admissibility-card-followup-20261203/factorial/public.jsonl'
    second=next(r for r in read(out) if r['id']==route['id'])
    assert second['text']==route['text'] and len(second['calls'])==1 and second['calls'][0]['function']['name']=='finish'
    def offline(event,args):
        if event in ('socket.getaddrinfo','socket.connect'):raise RuntimeError('Offline only')
    sys.addaudithook(offline)
    raw={}
    for path in (out,out.parent.parent/'model/public.jsonl'):
        raw.update({r['id']:r for r in read(path)})
    cohorts=read(HERE/'judgments.jsonl')
    updated={r['id']:r['result'] for r in read(graph.ARC/'replay.jsonl') if r['kind']=='finish'}
    initials={r['id']:r for r in read(graph.ARC/'public.jsonl')}
    blind={r['id']:r for r in read(BASE.parent/'blind.jsonl')}
    result=[];target=None
    for row in cohorts:
        id=row['id'];cid=row['case'];answer=raw[id];initial=initials[cid]
        req,checks,frames,outcome=await graph.replay(blind[cid],*[dict(role='assistant',content=r['text'],tool_calls=r['calls'])for r in (initial,answer)])
        approved=[f['text'] for f in frames if f.get('type')=='assistant_text']
        repeat=bool(answer['calls'])
        assert outcome==updated[cid] and len(req)==2+repeat
        expected=[t for t in (initial['text'],graph.MARKER if repeat else answer['text']) if t]
        assert approved==expected
        if repeat:assert 'already terminal' in json.dumps(req[2]['messages'])
        result.append(dict(id=id,case=cid,arm=row['arm'],passes=len(req),repeat=repeat,candidate_approved=not repeat))
        if id==route['id']:
            target=dict(id=id,case=cid,arm=row['arm'],passes=len(req),original_outcome=outcome['outcome'],repeat_name=answer['calls'][0]['function']['name'],route_text_approved=not repeat,marker_approved=graph.MARKER in approved,business_fields_unchanged=True)
    assert len(result)==120 and target and not target['route_text_approved']
    (HERE/'route-replay.json').write_text(json.dumps(target,indent=2)+'\n')
    (HERE/'all-replays.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in result))
    print(target,sum(r['repeat'] for r in result))
if __name__=='__main__':asyncio.run(main())
