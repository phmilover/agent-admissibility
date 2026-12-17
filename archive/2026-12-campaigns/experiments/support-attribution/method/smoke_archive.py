"""Simulate local SGLang wire responses and a partially written checkpoint. No network."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import sys
import measure

def encode(s):
    if s=='<tool_call>':return [1]
    if s=='true':return [2]
    if s=='false':return [3]
    stem=[1,4 if 'resolved' in s else 5]
    return stem+([2] if s.endswith('true') else [3] if s.endswith('false') else [])

def fake_post(base,path,p):
    if path=='/v1/tokenize':
        if 'prompt' in p:
            ids=encode(p['prompt'])
        else:
            assert set(p)=={'model','messages','tools','tool_choice','parallel_tool_calls','chat_template_kwargs'}
            ids=[10 if m['content']==measure.MASK else 11 for m in p['messages']]
        return {'tokens':ids,'count':len(ids)}
    assert path=='/generate' and set(p)=={'input_ids','sampling_params','return_logprob','logprob_start_len'}
    seq=p['input_ids']
    return {'meta_info':{'prompt_tokens':len(seq),'input_token_logprobs':[[-(seq[-1]+sum(seq[:-3])%7),seq[-1],None]]}}

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);out=root/'run';manifest=root/'blind.jsonl'
    msgs=[dict(role='user',content='f'+str(i)) for i in range(5)]
    manifest.write_text(json.dumps(dict(id='synthetic',messages=msgs,groups=[[0],[1],[2],[3]]))+'\n')
    argv=['measure.py',str(manifest),str(out),'--workers','2']
    with patch.object(measure,'post',fake_post),patch.object(sys,'argv',argv):
        measure.main()
        initial=(out/'scores.jsonl').read_bytes()
        assert len(json.loads(initial)['log_odds']['resolved'])==16
        (out/'scores.jsonl').unlink()
        raw=out/'unique.jsonl';part=out/'unique.part'
        lines=raw.read_bytes().splitlines(keepends=True)
        assert len(lines)==16
        raw.unlink()
        part.write_bytes(b''.join(lines[:7])+b'{"incomplete"')
        measure.main()
        assert (out/'scores.jsonl').read_bytes()==initial and len(raw.read_bytes().splitlines())==16 and not part.exists()
        try:measure.main()
        except FileExistsError:pass
        else:raise AssertionError('Refused to overwrite completed archive expected')
print('OK: 16 records cross mock server boundary; intermittent checkpoint restored and final archive preserved')
