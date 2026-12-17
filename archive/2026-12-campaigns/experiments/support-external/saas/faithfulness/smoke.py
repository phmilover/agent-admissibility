from experiment import MASK, compare, control, intervention, prepare, score

turns = [dict(role=r,text=t) for r,t in [('customer','aaaa'),('support_agent','OK'),
    ('customer','bbbb'),('support_agent','Still?'),('customer','cccc')]]
assert control(turns,3)==1
assert intervention(turns,3,True)[0]==dict(role='customer',text=MASK)
assert intervention(turns,3,False)[1]==turns[1]
assert [t['role'] for t in intervention(turns,3,True)]==[t['role'] for t in turns]
a=dict(id='T',mode='A',status='ok',prediction=dict(resolution='fixed',handoff='none'))
b=dict(id='T',mode='B',status='ok',prediction=dict(resolution='fixed',resolution_turn=3,
                                                   handoff='requested',handoff_turn=3))
h=[dict(id='T',turns=turns)]
local,blind=prepare(h,[a,b])
assert len(local)==2 and len(blind)==4
outputs=[dict(id=i['id'],mode='A',status='ok',prediction={'resolution':'fixed'
    if any(t['text']=='bbbb' for t in i['turns']) else 'not_stated','handoff':'none'}) for i in blind]
m=score(local,outputs)
assert all(e['difference']==1 for e in m['resolution']['same']['effects'].values())
assert m['resolution']['same']['verdict']=='insufficient' and m['handoff']['different']['complete']==1
for source,reason in [(None,'missing_source'),(True,'invalid_index'),(8,'invalid_index'),(2,'noncustomer_source')]:
    b['prediction']['resolution_turn']=source
    assert prepare(h,[a,b])[0][0]['reason']==reason
b['prediction'].update(resolution_turn=1,handoff='none',handoff_turn=None)
s,_=prepare([dict(id='T',turns=turns[:1])],[a,b])
assert [r['reason'] for r in s]==['single_customer','default_b']
assert compare([1,0,1],[0,1,1])['p']==.75
print('OK')
