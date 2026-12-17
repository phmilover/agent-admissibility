"""Independent reconstruction from labels and the native service call, without model predictions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_frame(turn, service):
    return next((frame for frame in turn['frames'] if frame['service']==service),{})


def inspect(sample, label, turns):
    assert set(sample)=={'id','history','operation','slot','options'}
    t=label['turn']; svc=label['service']; slot=sample['slot']
    prefix=[{'role':{'SYSTEM':'assistant','USER':'user'}[row['speaker']],'content':row['utterance']} for row in turns[:t+1]]
    assert prefix==sample['history'] and prefix[-1]['role']=='user'
    a=read_frame(turns[t-1],svc)['actions']
    confirmed=[x['canonical_values'] for x in a if x['act']=='CONFIRM' and x['slot']==slot]
    assert len(confirmed)==1 and len(confirmed[0])==1
    old=confirmed[0][0]
    user=read_frame(turns[t],svc)['actions']
    acts={x['act'] for x in user}
    if label['kind']=='correction':
        assert acts=={'NEGATE','INFORM'}
        new=[x['canonical_values'] for x in user if x['slot']==slot and x['act']=='INFORM']
        assert len(new)==1 and len(new[0])==1
        value=new[0][0]
        assert set(sample['options'])=={value,old} and old!=value
    else:
        assert acts in ({'AFFIRM'},{'AFFIRM','REQUEST'})
        value=old
    assert sample['options'][label['expected_index']]==value and len(set(sample['options']))==2
    for later in turns[t+1:]:
        frame=read_frame(later,svc)
        edits=[x['canonical_values'] for x in frame.get('actions',[]) if later['speaker']=='USER'
               and x['act']=='INFORM' and x['slot']==slot]
        assert all(v==[value] for v in edits)
        call=frame.get('service_call',{})
        if call.get('method')==sample['operation']:
            assert call['parameters'][slot]==value
            return
    raise AssertionError('No matching native action')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['train','test','assets','vault']:
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    manifest=json.loads((args.assets/'manifest.json').read_text())
    seen=set()
    groups={}
    summaries={}
    for part in ['dev','test','external']:
        tag='official_external' if part=='external' else part
        inputs=args.assets/(part+'-inputs.jsonl')
        keys=(args.assets if part=='dev' else args.vault)/(part+'-key.jsonl')
        for p,checksum in [(inputs,'inputs_sha256'),(keys,'key_sha256')]:
            assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[tag][checksum]
        lookup={r['id']:r for r in records(inputs)}
        gold=records(keys)
        by_shard={}
        full_text=[]; endings=[]; replies=[]; relative=Counter()
        native=Counter(); group=Counter()
        for g in gold:
            row=lookup[g['id']]
            uid=(g['source'],g['dialogue'])
            assert uid not in seen; seen.add(uid)
            file=(args.test if g['source']=='test' else args.train)/f"dialogues_{int(g['dialogue'].split('_')[0]):03d}.json"
            if file not in by_shard:
                by_shard[file]={d['dialogue_id']:d['turns'] for d in json.loads(file.read_text())}
            inspect(row,g,by_shard[file][g['dialogue']])
            native[g['kind']]+=1
            group[g['service'],g['operation'],g['slot'],g['kind']]+=1
            if 'date' in g['slot'] and g['kind']=='correction' and re.search(r'\b(today|tomorrow|this|next)\b',row['history'][-1]['content'],re.I):
                relative['date_correction_with_temporal_marker']+=1
            full_text.append(tuple(t['content'].casefold().strip() for t in row['history']))
            endings.append(full_text[-1][-2:]);replies.append(full_text[-1][-1])
        assert len(gold)==len(lookup)
        groups[part]=(full_text,endings,replies)
        summaries[part]={'verified_native':native,'first_option_is_correct':sum(g['expected_index']==0 for g in gold),
                         'dialogues':len(gold),'relative_timing_marker_count':relative,
                         'support_triples':len({k[:3] for k in group})}
    for target in ['test','external']:
        summaries[target]['test_rows_seen_in_development']={
            name:sum(x in set(a) for x in b) for name,a,b in zip(['full_prefix','last_exchange','last_reply'],groups['dev'],groups[target])}
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    main()
