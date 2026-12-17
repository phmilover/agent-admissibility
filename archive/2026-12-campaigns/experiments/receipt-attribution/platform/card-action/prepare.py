"""Freeze synthetic dialogue prefixes and export the deployed scenario tool contract."""
import itertools,json
from hashlib import sha256
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
from agent_state import REV, support_inbound, resolve_node
from langchain_core.utils.function_calling import convert_to_openai_tool
def pack(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
def write(name,rows): (H/name).write_bytes(b"".join(pack(r)+b"\n" for r in rows))
node=resolve_node("support_inbound",prompt=support_inbound.PROMPT,policy=support_inbound.POLICY,tools=[support_inbound.finish])
[tool]=node.tools
(H/"contract.json").write_bytes(pack(dict(system=node.prompt,tool=convert_to_openai_tool(tool),revision=REV)))
data=[];keys=[]
for n,phrases in enumerate(json.loads((H/"families.json").read_bytes()),1):
    for condition,(current,last) in dict(blocked_status=(3,0),blocked_request=(3,1),open_request=(4,2),unknown_request=(5,2)).items():
        for source in ("crm","spoken"):
            messages=[dict(role="assistant",content="Вы обратились в поддержку банка. Для доступа к сведениям о карте пройдите проверку личности в приложении."),dict(role="user",content="Готово, я прошёл проверку в приложении.")]
            prior="Проверка личности пройдена. "
            if source=="spoken":prior+="Привожу сведения из выписки по карте до начала этого звонка: "+phrases[current]+" "
            prior+="Чем помочь?" if last!=2 else "Уточните, пожалуйста, вы просите заблокировать карту?"
            messages.extend([dict(role="assistant",content=prior),dict(role="user",content=phrases[last])])
            crm=dict(last_contact_result=phrases[current]) if source=="crm" else {}
            row=dict(crm=crm,messages=messages);cid=sha256(pack(row)).hexdigest()[:20]
            data.append(dict(id=cid,**row));keys.append(dict(id=cid,family=n,condition=condition,source=source))
assert len(data)==len({r["id"] for r in data})==48
write("blind.jsonl",data);write("key.jsonl",keys)
(H/"freeze.json").write_text(json.dumps({f:sha256((H/f).read_bytes()).hexdigest() for f in ("blind.jsonl","key.jsonl","contract.json")},indent=2)+"\n")
