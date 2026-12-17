"""Measure observability within original XML segments. Never join separate radio clips."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tarfile
import xml.etree.ElementTree as ET

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    p=parser.parse_args().archive
    assert hashlib.sha256(p.read_bytes()).hexdigest()=="3df8028b1de79a031e09142a17bb00c46682a6d1f4f41a08b243f440b5f4c429"
    count=Counter()
    witnesses=[]
    with tarfile.open(p) as arc:
        for f in arc:
            if not f.name.endswith(".xml"): continue
            count["files"]+=1
            segments=[]
            for s in ET.fromstring(arc.extractfile(f).read()).findall("segment"):
                text=s.findtext("text") or ""
                label=(s.findtext("speaker_label") or "").lower()
                segments.append((label,text))
                count["segments"]+=1
                words=re.sub(r"\[/?#\w+\]"," ",text.lower())
                if re.search(r"\b(?:hear|heard|hearing|read you|read me|readability|reading you|read (?:one|two|three|four|five)|signal strength|radio check|loud and clear|five by five)\b",words):
                    count["audio_cues"]+=1
                    witnesses.append((f.name,label,words))
                if re.search(r"\bsay again\b",words):
                    count["say_again"]+=1
            for i,((speaker,notice),(recipient,answer)) in enumerate(zip(segments,segments[1:])):
                if "atco" not in speaker or not recipient or "atco" in recipient:continue
                if "[#value]" not in notice.lower():continue
                count["atco_value_next_other"]+=1
                has_value="[#value]" in answer.lower()
                count["receiver_value"]+=has_value
                next_giver=i+2<len(segments) and "atco" in segments[i+2][0]
                count["with_following_atco"]+=next_giver
                count["receiver_value_and_following_atco"]+=has_value and next_giver
    print(json.dumps(count,sort_keys=True)); print("Cue files:",[(i,role) for i,role,_ in witnesses])
    for _,_,text in witnesses:
        # Only display a limited context around reception phrases locally.
        match=re.search(r"hear|read you|readability|reading you|radio check|loud and clear|five by five",text)
        if match:print(text[max(0,match.start()-16):match.end()+30])
if __name__=="__main__":
    main()
