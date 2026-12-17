"""First calendar date irrespective of grammatical role, with the CRM year as default."""
from datetime import date
import re
M={s:i for i,s in enumerate("января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split(),1)}
PAT=re.compile(r"(?<!\d)(?:(\d{1,2})\.(\d{1,2})\.(\d{4})|(\d{1,2})\s+("+ "|".join(M)+r")(?:\s+(\d{4}))?)(?!\d)",re.I)
def predict(row):
    truth=date.fromisoformat(row["next_payment_date"]);m=PAT.search(row["next_step"])
    if m:
        day,month,year,day2,month2,year2=m.groups()
        try:value=date(int(year or year2 or truth.year),int(month) if month else M[month2.lower()],int(day or day2))
        except ValueError:return dict(kind="other",span="")
        return dict(kind="agree" if value==truth else "conflict",span=m.group())
    return dict(kind="other",span="")
