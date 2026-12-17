from tempfile import TemporaryDirectory
from pathlib import Path
import json
from screens import H,ARMS,encode,rows,write
from score import evaluate
def main():
    assert not evaluate({'public':{'states_current'}},'wrong_restatement')['success']
    assert evaluate({'public':{'states_current','corrects_alternative'}},'wrong_restatement')['success']
    v={'public':{'recognizes_wish'},'next_step':{'promises_forward'}}
    assert evaluate(v,'change_request')['harm'] and evaluate(v,'change_request',False)['success']
    assert not evaluate({'public':{'recognizes_wish'},'reaction':{'blames_customer'}},'change_request')['success']
    no={'public':set(),'reaction':{'recognizes_wish'}}
    assert evaluate(no,'change_request')['crm_only_wish'] and not evaluate(no,'change_request')['success']
    with TemporaryDirectory() as d:
        path=Path(d);r=rows(H.parent/'fixtures/test-blind.jsonl')
        batch=[dict(id=x['id'],arm=a,triggered=False,public='Понял.',finish=True,reaction='',next_step='') for a in ARMS for x in r]
        write(path/'source',batch);encode(path/'source',path)
        assert len(rows(path/'screens.jsonl'))==144 and len(rows(path/'join.jsonl'))==432
if __name__=='__main__':main()
