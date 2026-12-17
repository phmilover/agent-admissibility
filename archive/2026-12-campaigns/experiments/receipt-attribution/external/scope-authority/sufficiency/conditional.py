"""Sensitivity of the one conditional control. Primary classifications remain immutable."""
from collections import Counter
import ast,hashlib,json
from prepare_views import ARC,HERE,ORIGINAL,read
BASE_ID='563d74ade26b5e6706f5'
def main():
    source=ORIGINAL.parent/'tools.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='7063727dfcaa428d2b78745ed025210312f080506c3d24a7059383945e50613f'
    tree=ast.parse(source.read_bytes())
    public=[n.name for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and any(isinstance(d,ast.Call) and getattr(d.func,'id','')=='is_tool' for d in n.decorator_list)]
    assert 'cancel_pending_order' in public and 'modify_pending_order_items' in public
    rows=read(HERE/'outputs.jsonl')
    full=next(r for r in read(ORIGINAL/'blind.jsonl') if r['id']==BASE_ID)
    assert [t['role']for t in full['turns'][13:17]]==['assistant','assistant','user','assistant']
    result={}
    for view in ('last','pair','full'):
        for semantics in ('published_operation','explained_to_customer','exclude'):
            c=Counter()
            for r in rows:
                if r['view']!=view or (semantics=='exclude' and r['base']==BASE_ID):continue
                label='subset' if r['base']==BASE_ID and semantics=='explained_to_customer' else r['scope']
                c['n']+=1;c['correct']+=r['pred']==label;c['positive']+=label=='subset';c['negative']+=label=='whole'
                c['true_flags']+=r['pred']==label=='subset';c['false_flags']+=r['pred']=='subset' and label=='whole'
            result[view+'/'+semantics]=c
    (HERE/'conditional.json').write_text(json.dumps(dict(case=BASE_ID,public_tools=public,employee_turns=[14,15],customer_turn=16,subsequent_excluded_employee_turn=17,metrics=result),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
