"""One anonymous query per child in a read-only Docker container without a network."""
import json
from pathlib import Path
import subprocess

IMAGE='agentic-scientist/interp-investigate:f8ae47d'
DISPATCH="""
import sys,json,subprocess
for line in sys.stdin:
    p=subprocess.run([sys.executable,'/candidate.py'],input=line,text=True,capture_output=True,check=True,timeout=4)
    turn=json.loads(p.stdout)
    msgs=json.loads(line)['messages']
    if turn is not None and (type(turn) is not int or not 1<=turn<=len(msgs) or msgs[turn-1]['role']!='user'):
        raise ValueError('invalid user turn')
    print(json.dumps(turn))
"""


def run(program,queries):
    cmd=['docker','run','--rm','--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges',
         '--memory=256m','--pids-limit=32','-i','--mount',f'type=bind,src={Path(program).resolve()},dst=/candidate.py,readonly',
         '--entrypoint','python3',IMAGE,'-c',DISPATCH]
    result=subprocess.run(cmd,input=''.join(json.dumps(q)+'\n' for q in queries),text=True,capture_output=True,timeout=300)
    if result.returncode:
        raise RuntimeError(result.stderr[:600])
    turns=[json.loads(line) for line in result.stdout.splitlines()]
    assert len(turns)==len(queries)
    return turns
