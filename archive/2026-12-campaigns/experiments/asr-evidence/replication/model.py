"""One fixed diagnostic request per view. No alternate transcript or original label."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/"campaign"))
from capture_chat import capture, digest, packed

RUBRIC="""A system asks a restaurant-search confirmation question. Interpret only the displayed exchange. Does the customer's displayed response accept the specific proposition, reject it, or leave it unclear? A clear incompatible correction can deny a proposition, even without the word no. A vague or unintelligible fragment is unclear. Merely naming a value does not necessarily mean yes or no: use what the question actually proposes. The subject is the search constraint being confirmed, not a new unrelated word in the reply. Use multiple only for multiple separately confirmed constraints. Give the original question turn number; give the customer turn number for an interpretable agree or deny, otherwise null. This labels expressed preferences only. Return JSON with keys state, subject, question_turn, response_turn."""
SCHEMA={"type":"object","properties":{
    "state":{"type":"string","enum":["agree","deny","unclear"]},
    "subject":{"type":"string","enum":["food","area","pricerange","multiple","other"]},
    "question_turn":{"type":"integer"},"response_turn":{"type":["integer","null"]}},
    "required":["state","subject","question_turn","response_turn"],"additionalProperties":False}
def request(turns):
    return dict(model="qwen3.8-27b",messages=[dict(role="system",content=RUBRIC),
                dict(role="user",content=json.dumps(turns,ensure_ascii=False))],
                temperature=0,top_p=1,max_tokens=160,chat_template_kwargs={"enable_thinking":False},
                response_format={"type":"json_schema","json_schema":{"name":"confirmation","strict":True,"schema":SCHEMA}})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("blind",type=Path);p.add_argument("out",type=Path);p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    sha=digest(args.blind.read_bytes())
    assert sha==(HERE/"input.sha256").read_text().strip()
    rows=[json.loads(line) for line in args.blind.read_bytes().splitlines()]
    jobs=[(r["id"],"diagnostic",request(r["turns"])) for r in rows]
    assert len({j[0] for j in jobs})==len(rows)==198
    if args.dry_run:
        print(len(jobs),sha)
    else:
        capture(jobs,args.out,dict(input=sha,runner=digest(Path(__file__).read_bytes()),revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81"),31703)
