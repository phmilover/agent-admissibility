"""No server, model weights, or experiment outcomes required."""
from itertools import product
from design import FIT,TEST,estimate,x_value,spearman
from measure import suffixes,schedule
from evaluate import evaluate

def run():
    assert sorted((*FIT,*TEST))==list(range(16)) and 15 in TEST
    y=[1+4*x_value(m,1)-x_value(m,2) for m in range(16)]
    r=estimate(y)
    assert r['top']==r['loo_top']==1 and r['rho']==1 and r['presence_effects']==[0,7.8,-1.8,0]
    assert estimate([2]*16)['top'] is None and estimate([2]*16)['rho'] is None
    assert estimate([x_value(m,0)-x_value(m,1) for m in range(16)])['top'] is None
    synthetic={};keys={}
    for a,b in product([False,True],repeat=2):
        i=f'{a}/{b}';messages=[{'role':'user','content':v} for v in ['init','neutral',str(a),str(b),'goodbye']]
        synthetic[i]={'id':i,'messages':messages,'groups':[[0],[1],[2],[3]]}
        keys[i]=dict(mask_indices=[0,1,2,3],role_indices={'resolved':2,'escalate':3},family='one',
                     preliminary_resolved=False,preliminary_escalate=False,expected=dict(resolved=a,escalate=b),
                     pair_resolved=f'{not a}/{b}',pair_escalate=f'{a}/{not b}')
    _,lookup=schedule(synthetic)
    scores={}
    for i,g in keys.items():
        y={f:[(3 if g['expected'][f] else -3)*int(bool(m&(1<<p))) for m in range(16)] for f,p in [('resolved',2),('escalate',3)]}
        scores[i]=dict(log_odds=y,hashes=lookup[i])
    z=evaluate(scores,keys,synthetic)
    assert z['groups']['overall']['top_correct']==8
    for v in z['natural'].values():
        assert v['n']==v['observed_expected']==v['predicted_expected']==2 and v['collateral_sign_changes']==0
    print('OK: orthogonal fitting, held-out fidelity, ties, known source, natural flip, stable collateral field')

if __name__=='__main__':run()
