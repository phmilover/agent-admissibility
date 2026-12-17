"""Private in-memory excerpts. Keep unlisted words and all numerals out of reader inputs."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
from selection import selected
SOURCE=Path.home()/"bm-work/sites/admissibility-harper-timing-20261203/source"
REV="0bd721e877c4a85d8c13ff837e68661ea6200a98"
SAFE=set("""a an am are as at all also and any anything about able after again already another around asking assistant actually affirmative account accounts amount available application appointment apply applying approved appreciate assistance assist authorization authorize authorization authorized automated bank banker banking balance before begin beginning being better bill bills block both business but by can cancel cancellation canceled cancelled card cards cash change changed check checking checks choose client close closed confirm confirmation contact continue correct could credit current currently customer debit decide deposit deposited deposits detail details did do does doing don't down due during either else email end ending enough enroll even exactly expire expired expiration explain fee fees file fill final find fine finish first for form forward found from funds further get getting give go going good got great had half happy has have he hear heard hello help helping here hey hi history hold home how however i i'd i'll i'm if in include included information instead interest into is issue it it's its just kind know last later leave let like loan lock locked look looking mail make making manager may me mean member message minute minutes money month more mortgage most much my name need needed needs new next nice no not now number of off offer office oh okay ok on once one online only open opened opening or order other our out over own paid password past pay payment pending personal phone pin place please positive possible prefer previous proceed process provide provided putting question questions quite rate reach ready really reason receipt receive received recent recently record regarding request requested requesting require required reset right routing running said same savings saw say saying scheduled second see seem select send sending sent service set shall she should sign since sir so social somebody someone something sorry sounds speak speaking specific spell start started statement status still stop submit submitted such sure system take tell telling text than thank thanks that that's the their them then there there's these they thing things think this those through time to today transaction transactions transfer transferred transferring transfers try trying turn type uh um understand unfortunately until up update updated us use used using valid verify verified very wait want wanted wants was way we we'd we'll we're well were what what's when where whether which while who whole why will with withdraw withdrawal without work would wrong yeah yep yes yesterday yet you you'd you'll you're your yours zero""".split())
SAFE.update("address addresses destination source origin originating recipient receiving outgoing incoming repeat repeated digit digits letters letter lost missing misplaced stolen checkbook book books checkbooks been replacement replaced ordered initiated submitted created report reported reporting issued case ticket claim dispute refund street avenue road lane drive apartment unit payee mhm huh mm mhmm ah uhh uhm called calling overdraft review read back alright perfect identify identification set having filed issuing submitting review requesting reissue reissued remaining adding added billing dollar dollars charges bankcard deactivated blocked freeze frozen fraud fraudulent theft ship shipped mailed postal package action accrued types primary secondary suspend secure completed successfully bye goodbye welcome laughter noise inaudible cough chuckle speaking umm hmm mmm uh huh hm hum digit digits numbers order exactly group grouping verification pieces lost".split())

def safe(text):
    out=[]
    for word in re.findall(r"[a-z]+(?:'[a-z]+)?|\d+|[?!.,]",text.lower()):
        placeholder=word not in SAFE and word not in "?!.,"
        w="[masked]" if placeholder else word
        if w!="[masked]" or not out or out[-1]!=w:
            out.append(w)
    return re.sub(r"(?:\[masked\] )?(?:first|second) (?:street|avenue|road|lane)(?: \[masked\])?", "[private address]", " ".join(out))
def hashid(text,n=20):
    return hashlib.sha256(text.encode()).hexdigest()[:n]
def load_views():
    assert subprocess.check_output(["git","-C",SOURCE,"rev-parse","HEAD"],text=True).strip()==REV
    chosen=selected(); ids={r["id"]:r for r in chosen}; calls={r["call"] for r in chosen}
    views={}
    for path in (SOURCE/"data/transcript").glob("*.json"):
        if hashid(path.stem,16) not in calls:
            continue
        doc=sorted(json.loads(path.read_bytes()),key=lambda r:r["start_timestamp_ms"])
        for i,r in enumerate(doc):
            id=hashid(f"{path.stem}/{r['index']}")
            if id not in ids:continue
            p=doc[i-1];e=ids[id]
            assert hashid(f"{path.stem}/{p['index']}")==e["previous"]
            words=p["transcript"].split()
            completed=[w for w,o,d in zip(words,p["word_offsets_ms"],p["word_durations_ms"],strict=True)
                       if p["start_timestamp_ms"]+o+d<=r["start_timestamp_ms"]]
            assert len(completed)==e["complete"]
            views[id]={label:dict(employee=safe(s),customer=safe(r["human_transcript"])) for label,s in [
                       ("before"," ".join(completed)),("after",p["transcript"]),("human_full",p["human_transcript"])]}
    assert set(views)==set(ids)
    return views
