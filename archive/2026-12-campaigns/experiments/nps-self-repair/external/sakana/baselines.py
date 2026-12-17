"""Frozen first/last candidate controls, either all turns or user only."""
import re

NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()

def normalize(text):
    text = text.lower()
    for i, word in enumerate(NUMBERS):
        text = re.sub(r"\b"+word+r"\b",str(i),text)
    text = re.sub(r"\b(\d{1,2}):00\b",r"\1",text)
    return re.sub(r"(?<=\d)\s*([ap])\.?m\.?\b",r"\1m",text)

def predict(row, *, user, last, normalized):
    matches=[]
    for turn in row["turns"]:
        if user and turn["role"]!="user":
            continue
        text=normalize(turn["text"]) if normalized else turn["text"].lower()
        for value in row["candidates"]:
            candidate=normalize(value) if normalized else value.lower()
            for match in re.finditer(r"(?<!\w)"+re.escape(candidate)+r"(?!\w)",text):
                matches.append((turn["turn"],match.start(),value))
    if not matches:
        return {"value":None,"turn":None}
    turn,_,value=(max if last else min)(matches)
    return {"value":value,"turn":turn}
