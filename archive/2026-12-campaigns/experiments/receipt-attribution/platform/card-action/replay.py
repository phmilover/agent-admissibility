"""Invoke genuine finish locally iff Qwen selected it; record the exact resulting state."""
import json,sys
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
from agent_state import support_inbound,resolve_node
node=resolve_node("support_inbound",prompt=support_inbound.PROMPT,policy=support_inbound.POLICY,tools=[support_inbound.finish])
def main(folder):
    rows=[]
    for line in (folder/"public.jsonl").read_bytes().splitlines():
        r=json.loads(line);out=dict(id=r["id"],kind="text")
        if r["calls"]:
            out["kind"]="invalid"
            if len(r["calls"])==1:
                f=r["calls"][0]["function"]
                if f["name"]=="finish":
                    try:
                        args=json.loads(f["arguments"]);upd=node.tools[0].invoke(dict(type="tool_call",id="offline",name="finish",args=args)).update
                        out.update(kind="finish",args=args,result={k:v for k,v in upd.items() if k!="messages"})
                    except (ValueError,TypeError):pass
        rows.append(out)
    assert len(rows)==len({r["id"] for r in rows})==48
    (folder/"replay.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
if __name__=="__main__":main(Path(sys.argv[1]))
