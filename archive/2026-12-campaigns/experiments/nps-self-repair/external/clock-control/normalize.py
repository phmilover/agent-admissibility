"""Normalize candidate clocks only when one candidate agrees with the stated time."""
import re

NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()
CLOCK = re.compile(r"(?<![\w:])(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)(?:[ \t]*(?P<period>[ap])\.?m\.?(?!\w))?(?![\w:])",re.I)
CANONICAL = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")


def project(row):
    candidates = row["candidates"]
    clocks = {v: tuple(map(int,v.split(":"))) for v in candidates if CANONICAL.fullmatch(v)}
    word_map = {word: str(i) for i,word in enumerate(NUMBERS) if str(i) in candidates}

    def clock(match):
        h = int(match["h"])
        minute = int(match["m"])
        period = match["period"]
        if period:
            if not 1<=h<=12:
                return match.group()
            hours = {h % 12 + (12 if period.lower()=="p" else 0)}
        elif h==0 or h>12 or match["h"].startswith("0"):
            hours = {h}
        else:
            hours = {h%12,h%12+12}
        valid = [v for v,(hour,m) in clocks.items() if m==minute and hour in hours]
        if len(valid)!=1:
            return match.group()
        # The period in "p.m." may double as the sentence-ending punctuation.
        rest = match.string[match.end():].lstrip()
        sentence_end = not rest or rest[0].isupper()
        suffix = "." if match.group().endswith(".") and sentence_end else ""
        return valid[0]+suffix

    turns = []
    for t in row["turns"]:
        text = CLOCK.sub(clock,t["text"]) if clocks else t["text"]
        if word_map:
            text = re.sub(r"\b(?:"+"|".join(word_map)+r")\b",lambda m:word_map[m.group().lower()],text,flags=re.I)
        turns.append(dict(t,text=text))
    return dict(row,turns=turns)
