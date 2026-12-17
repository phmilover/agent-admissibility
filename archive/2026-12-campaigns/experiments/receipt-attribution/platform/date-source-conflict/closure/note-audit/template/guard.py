"""Flag disagreement only inside a single whole payment-expectation template."""
from datetime import date
import re
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline import M, PAT

FORM=re.compile(r"Ожидание платежа\s+("+PAT.pattern+r")\s*[.!]?\s*",re.I)


def check(crm_iso, note):
    match=FORM.fullmatch(note.strip())
    if not match:
        return "skip",""
    text,day,month,year,word_day,word_month,word_year=match.groups()
    d=int(day or word_day)
    m=int(month) if month else M[word_month.lower()]
    y=int(year or word_year) if year or word_year else None
    try:
        date(y or 2000,m,d)
        crm=date.fromisoformat(crm_iso)
    except ValueError:
        return "skip",""
    same=(d,m)==(crm.day,crm.month) and y in (None,crm.year)
    return ("consistent_components" if same else "conflict"),text
