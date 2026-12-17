"""Audit surface matches of canonical values in actual customer corrections."""
import calendar
import datetime
import json
from pathlib import Path
import re
import sys
import unicodedata

NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def tokens(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def aliases(value):
    choices = {value}
    if value.isdecimal() and int(value) < len(NUMBERS):
        choices.add(NUMBERS[int(value)])
    if re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
        hour, minute = map(int, value.split(":"))
        period = "am" if hour < 12 else "pm"
        twelve = hour % 12 or 12
        clocks = [f"{twelve}:{minute:02d}"]
        if minute == 0:
            clocks.append(str(twelve))
        for clock in clocks:
            choices.update([f"{clock}{period}", f"{clock} {period}", f"{clock} {period[0]}.{period[1]}."])
        if value in ("12:00", "00:00"):
            choices.add("noon" if hour else "midnight")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            date = datetime.date.fromisoformat(value)
        except ValueError:
            return choices
        day = date.day
        suffix = "th" if 10 <= day % 100 <= 20 else {1:"st",2:"nd",3:"rd"}.get(day % 10, "th")
        for month in [calendar.month_name[date.month], calendar.month_abbr[date.month]]:
            for form in [str(day), f"{day}{suffix}"]:
                choices.update([f"{month} {form}", f"{form} of {month}"])
    return choices


def present(value, text, expand):
    reference = " " + tokens(text) + " "
    return any(" " + tokens(alias) + " " in reference for alias in aliases(value) if expand or alias == value)


def evaluate(rows):
    results = {}
    for expand, method in [(False, "literal"), (True, "normalized")]:
        counts = {}
        for r in rows:
            text = r["history"][-1]["content"]
            old = present(r["stale"], text, expand)
            new = present(r["current"], text, expand)
            key = {(0,0): "neither", (1,1): "both", (0,1): "current_only", (1,0): "stale_only"}[old,new]
            counts[key] = counts.get(key, 0) + 1
        results[method] = counts
    return results


if __name__ == "__main__":
    assert not present("1", "11 people", True)
    assert present("19:30", "make it 7:30 p.m.", True)
    assert not present("19:30", "make it 7:30 a.m.", True)
    assert present("2019-03-11", "the 11th of March", True)
    assert present("2", "two people", True)
    assert aliases("2019-13-01") == {"2019-13-01"}
    root = Path(__file__).resolve().parents[1]
    cases = list(map(json.loads, (root / "context-grounding/cases.jsonl").read_text().splitlines()))
    print(json.dumps({s: evaluate([r for r in cases if r["split"] == s]) for s in sys.argv[1:]}, indent=2))
