"""Enumerate all eight task-99 dialogues, including those without a target call."""
from prepare import ARC,BASE,HERE,h,read,write
import json,re

def main():
    key=read(HERE/'labels.jsonl');rows=[];excerpts=[]
    for archive,path in [('GPT5',BASE/'gpt5-inspect.json'),('Claude',BASE/'replication/source.json')]:
        for sim in json.loads(path.read_bytes())['simulations']:
            if str(sim['task_id'])!='99':continue
            sid=h(archive+'/'+sim['id'])
            prior=[r for r in key if r['sim']==sid]
            tools=[];public=[]
            for j,m in enumerate(sim['messages']):
                tools.extend(t['name'] for t in (m.get('tool_calls') or []))
                if m['role'] in ('user','assistant') and m.get('content'):
                    public.append(dict(role=m['role'],text=m['content'],index=j))
            rows.append(dict(archive=archive,sim=sid,successes=sum(r['success']for r in prior),calls=len(prior),scopes=[r['scope']for r in prior],transferred='transfer_to_human_agents'in tools))
            excerpts.append(dict(sim=sid,archive=archive,public=public))
    assert len(rows)==8
    write(HERE/'task99.jsonl',rows);write(ARC/'task99-private.jsonl',excerpts)
if __name__=='__main__':main()
