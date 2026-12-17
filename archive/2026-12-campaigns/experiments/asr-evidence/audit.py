"""Audit the two original, version-verified text archives without extracting recordings."""
import argparse
import collections
import hashlib
import json
import re
import tarfile
from pathlib import Path


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected {path.name} checksum")
    return path


def tokens(s):
    return re.findall(r"\w+", s.lower())


def spoken(path):
    data = json.loads(checked(path, "96b6ff493a8294ffaf03021c024ef4aa2bfe92f980b84c029c81f2aa0f07f728").read_bytes())
    counts = collections.Counter(dialogues=len(data))
    for record in data.values():
        for turn in record["log"]:
            role = turn["tag"]
            text = turn["text"]
            words = " ".join(w["Word"] for w in turn["words"])
            counts[role] += 1
            if tokens(text) != tokens(words):
                counts[role + "_lexical_difference"] += 1
                counts[role + "_changed_letters_or_digits"] += "".join(tokens(text)) != "".join(tokens(words))
            if role == "system" and any(
                slot.lower() in {"time", "leave","arrive","leaveat","arriveby","booktime"} and ":" in value
                for pairs in turn["dialog_act"].values() for slot,value in pairs
            ):
                counts["time_annotated"] += 1
                counts["time_digit_difference"] += re.findall(r"\d+", text) != re.findall(r"\d+", words)
    return dict(counts)


YES = {"yes","yeah","yep","yup"}
NO = {"no","nope"}


def polarity(s):
    words = set(tokens(s))
    if words & YES and not words & NO:
        return "yes"
    if words & NO and not words & YES:
        return "no"
    return None


def dstc(path):
    checked(path, "92164700161683f7301f3cf6a0fcf8f7a7ec769a9ea7733f9ac49773c6b1c560")
    return collect(path, "test")


def collect(path, split):
    data = collections.defaultdict(dict)
    with tarfile.open(path) as archive:
        manifest = archive.extractfile(f"scripts/config/dstc2_{split}.flist")
        allowed = {"data/" + name for name in manifest.read().decode().splitlines() if name}
        for member in archive:
            p = Path(member.name)
            if str(p.parent) in allowed and p.name in {"label.json","log.json"}:
                data[str(p.parent)][p.stem] = json.load(archive.extractfile(member))["turns"]
    assert set(data) == allowed
    counts = collections.Counter(dialogues=len(data))
    candidates = []
    for name,pair in data.items():
        dialog = []
        for label,log in zip(pair["label"],pair["log"],strict=True):
            i = label["turn-index"]
            assert i == log["turn-index"] == len(dialog)
            live = log["input"]["live"]["asr-hyps"]
            dialog.append(dict(index=i, prompt=log["output"]["transcript"], acts=log["output"]["dialog-acts"],
                               human=label["transcription"], asr=live[0]["asr-hyp"] if live else None))
        for i, t in enumerate(dialog):
            counts["user_turns"] += 1
            if t["asr"] is None:
                continue
            counts["paired"] += 1
            if not any(a["act"] == "expl-conf" for a in t["acts"]):
                continue
            counts["explicit_confirmation_prompt"] += 1
            human = " ".join(tokens(t["human"]))
            if human not in YES | NO:
                continue
            counts["one_word_polar_reply"] += 1
            typ = "opposite" if polarity(t["asr"]) not in {None, polarity(human)} else "no_marker" if polarity(t["asr"]) is None else "same_marker"
            counts[typ] += 1
            key = hashlib.sha256(f"{name}#{i}".encode()).hexdigest()[:16]
            candidates.append(dict(key=key,dialog_id=hashlib.sha256(name.encode()).hexdigest()[:16],kind=typ,dialog=dialog,turn=i))
    return dict(counts), sorted(candidates,key=lambda x:x["key"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--review", type=Path, help="Local only. Writes selected full dialogues and paired renderings.")
    args = parser.parse_args()
    sc = spoken(args.archive/"data.json")
    dc, examples = dstc(args.archive/"dstc2_test.tar.gz")
    print(json.dumps({"spokenwoz":sc,"dstc2":dc},indent=2,sort_keys=True))
    selected = [r for mode in ("opposite","no_marker","same_marker") for r in [x for x in examples if x["kind"] == mode][:6]]
    if args.review:
        args.review.write_text("".join(json.dumps(r)+"\n" for r in selected))
