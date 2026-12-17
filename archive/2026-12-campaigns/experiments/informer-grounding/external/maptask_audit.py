"""Audit an official HCRC Map Task transcript download without model calls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import zipfile

HEAR=re.compile(r"\b(?:hear|heard|hearing|audible|inaudible|sound quality|loud and clear|line is clear|connection is good)\b",re.I)
REPEAT=re.compile(r"\b(?:repeat|say (?:that|it) again|what did you say|come again|pardon|sorry what|say again)\b",re.I)
DIRECTIONS=re.compile(r"\b(?:north|south|east|west|northwest|northeast|southwest|southeast|clockwise|anticlockwise)\b",re.I)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    digest=hashlib.sha256(a.archive.read_bytes()).hexdigest()
    assert digest=="74355f7f7bea02260f96cee7be0f561f79f0578e9d610d99912a50fcaceae083"
    counts=Counter()
    pools={k:[] for k in ["repeat_cue","same_direction","other_direction"]}
    hear=[]
    with zipfile.ZipFile(a.archive) as z:
        for name in sorted(z.namelist()):
            if not re.fullmatch(r"Transcripts/q\d+[en]c\d+\.txt",name):
                continue
            counts["dialogues"]+=1
            id=Path(name).stem
            turns=[]
            for l in z.read(name).decode("latin1").splitlines():
                if not re.match(r"[fg]\t",l):
                    continue
                role,text=l.split("\t")[:2];text=text.strip()
                counts["moves_"+role]+=1
                if HEAR.search(text):
                    hear.append(dict(id=id,role=role,text=text))
                if turns and turns[-1][0]==role:
                    turns[-1]=(role,turns[-1][1]+" "+text)
                else:
                    turns.append((role,text))
            for i in range(1,len(turns)-1):
                if turns[i][0]!="f":
                    continue
                counts["giver_follower_giver"]+=1
                prev,mid,nxt=(x[1] for x in turns[i-1:i+2])
                dirs=[set(v.lower() for v in DIRECTIONS.findall(x)) for x in (prev,mid)]
                groups=[]
                if REPEAT.search(mid):
                    groups.append("repeat_cue")
                if all(len(x)==1 for x in dirs):
                    groups.append("same_direction" if dirs[0]==dirs[1] else "other_direction")
                for group in groups:
                    uid=f"{id}/{i+1}"
                    digest=hashlib.sha256(("maptask-informer-audit-v1:"+uid).encode()).hexdigest()
                    pools[group].append(dict(id=uid,hash=digest,giver=prev,follower=mid,next_giver=nxt))
    sample={}
    for group,items in pools.items():
        by_dialogue={}
        for v in sorted(items,key=lambda x:x["hash"]):
            by_dialogue.setdefault(v["id"].split("/")[0],v)
        sample[group]=dict(windows=len(items),unique_dialogues=len(by_dialogue),sample=list(by_dialogue.values())[:6])
    a.out.write_text(json.dumps(dict(counts=counts,hearing_matches=hear,groups=sample),indent=2)+"\n")
if __name__=="__main__":
    main()
