from tempfile import TemporaryDirectory
from pathlib import Path
import json
import run
calls=[]
def mock(_,req):
    view=json.loads(req["messages"][-1]["content"]); assert set(view) in ({"reply","target"},{"reply","target","context"})
    calls.append(view)
    return dict(choices=[dict(message=dict(tool_calls=[dict(function=dict(name="record_stance",arguments=json.dumps(dict(stance="other",quote=view["target"]))))]))])
with TemporaryDirectory() as t:
    output=Path(t)
    fn=lambda:run.run(run.BLIND,run.EXPECTED,output,mock)
    result=fn();assert result["logical"]==320 and result["cases"]==160 and len(calls)==result["unique"]
    assert fn()==result and len(calls)==result["unique"]
    next((output/"records").glob("*.json")).unlink()
    assert fn()==result and len(calls)==result["unique"]+1
    print(result)
