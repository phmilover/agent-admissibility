"""Publish only approved generic words from three quoted turns per public roleplay."""
import json
from pathlib import Path
import re
import sys
from select_offers import HERE,lookup

WORDS=set("""
permission authorization initiate international domestic online automatic automated electronic deactivate deactivate disable disabled lost missing stolen interested initiate execute debit deduct fees fee cost leave remaining remainder remaining permanently identity identity authorize authorise consult contact associated original original beneficiaries recipient beneficiary destination originating destination minimum maximum sure certain verify balance teller cashier atm deposit routing valid valid invalid resend reorder hold funds
a able about absolutely access account accounts accrued activate activated activation actually add added additional address addresses agent agents agree agreed ahead all allow allowed already also alright am an and another any anything application apply applying approved are as ask asked asking at authorize authorized authorizing available back balance balances bank banking banks be because been before being between bill bills both branch branches business but by
call called calling calls can cancel cancellation cancelled canceled cancelling canceling cannot card cards case cash cashier change changed changes changing charge charged charges charging check checking checks cheque cheques choose chose claim claims clear close closed closing collection come company complete completed confirm confirmation confirmed confirming connect connected connecting contact continue correct correctly could course credit credits current customer
date day debit decline declined deposit deposited deposits detail details did didn't different direct directly dispute disputed do does doesn't doing don't done down electronic email emailed end enough even ever every exactly existing explain explained expiration expired extend fees file filed filing filled financial fine first for form forms freeze from frozen full fund funds further
get getting give given gives go goes going good got great had half handle happen has have haven't having he hear heard help here hi hold how however huh
i i'd i'll i'm i've if in incoming incorrect information initiate initiated initiating inquiry instructions insurance interested into is isn't it it's its just keep know last late later leave left let let's like likely link linked little loan local locked looking looks lost lot mail mailed main make makes making manager may maybe me mean means meantime member might minute missing mobile modification money more most move moved moving much must my myself
need needed needs never new next no nope normal not nothing now number numbers of off offer offered offering oh ok okay on once online only open opened opening operation operations option options or order ordered ordering other our out over own paid paper part pass password past pay paying payment payments pending personal person phone place placed please possible prefer preference preferred previous prior probably procedure proceed process processed processing product provide provided providing put putting question questions quite rate ready really receive received receiving recent recently record recorded reference refund refunded regarding registered related remain remember remove removed removing renew reopen repeat replace replaced replacement replacing report reported reporting representative request requested requesting required reset resetting resolve rest return returned reverse reversed right routing said same save saving savings say says schedule scheduled scheduling second see seems send sending sent service services set setting setup she should shouldn't since sir so some something sorry sounds speak speaking specific start started starting statement statements status stay still stop stopped stopping submit submitted submitting such support sure switch switched system take taken takes taking talk tell telling than thank thanks that that's the their them then there there's these they they're thing things think this those through time to today together told too track transaction transactions transfer transferred transferring transfers try trying turn type uh um understand understood unfortunately unfreeze unlock until up update updated updating us use used using usually verify verifying verification via wait want wanted wanting wants was wasn't way we we'd we'll we're we've well went were what what's whatever when where which while who whole why will willing wire wired wiring wish with withdraw withdrawal withdrawals won't work works would wouldn't yeah yep yes yesterday yet you you'd you'll you're you've your yours zip
""".split())
# Protect identifiers even when an English name or street token is also a common word.
SCRUB=re.compile(r"\b(?:my name is|your (?:first |last |full )?name is|my email is|email address is|my address is|located at|account number is|routing number is|street address is|speaking with)\b[^.?!;]*",re.I)
LEX=re.compile(r"\[[^\]]+\]|[\w.%+\-]+@[\w.\-]+|https?://\S+|\d[\d.,-]*|[A-Za-z]+(?:['’][A-Za-z]+)*|[.,?!;:]|\S")
PUNCT=set(".,?!;:")


def redact(text):
    text=SCRUB.sub("[redacted]",text)
    parts=[]
    for token in LEX.findall(text):
        word=token.lower().replace("’","'")
        if word in PUNCT:
            parts.append(word);continue
        if word not in WORDS:
            if not parts or parts[-1]!="[…]":parts.append("[…]")
            continue
        parts.append(word)
    s=" ".join(parts)
    return re.sub(r" +([.,?!;:])",r"\1",s)


def build(source):
    db=lookup(source)
    slots=json.loads((HERE/"inventory.json").read_text())["candidates"]
    blind=[]
    for r in slots:
        turns=[]
        for n in (r["initial"],r["question"],r["reply"]):
            orig=db[r["id"]][n-1]
            turns.append(dict(turn=n,role=orig["speaker_role"].lower(),text=redact(orig["utterance"])))
        assert [x["role"] for x in turns]==["customer","agent","customer"]
        blind.append(dict(id=r["id"],turns=turns))
    (HERE/"blind.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in blind))


if __name__=="__main__":
    build(Path(sys.argv[1]))
