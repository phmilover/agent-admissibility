"""Convert the independent accepted address judgments to native outcome labels."""
import json
from pathlib import Path
import sys
from prospective import read,write_once

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments/native-call-probe'))
from labels import label


if __name__=='__main__':
    generated,independent,original=(read(Path(x)) for x in sys.argv[1:4])
    assert generated.keys()==independent.keys()==original.keys()
    decisions=[]
    for k,g in generated.items():
        r=independent[k]
        source=original[k]
        assert not r['ambiguous'] and (r['mode']=='finish')==(source['state']=='chosen')
        args=dict(reissue_confirmed=True,address=r['address'],upsell_offered=r['product'],upsell_accepted=r['upsell_accepted'])
        if r['mode']=='finish':
            assert args==source['expected']
        outcome,wrong=label(g,dict(mode=r['mode'],arguments=args))
        decisions.append(dict(id=k,outcome=outcome,wrong_fields=wrong))
    write_once(Path(sys.argv[4]),''.join(json.dumps(r)+'\n' for r in decisions))
