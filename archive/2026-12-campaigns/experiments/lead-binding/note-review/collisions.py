"""Find real handler notes that are correct in one dialogue and swapped in another."""
from collections import Counter, defaultdict
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
    by_note=defaultdict(list)
    for line in (HERE/"rows.jsonl").read_text().splitlines():
        r=json.loads(line)
        if r["kind"] in {"correct","swap_both"}:
            by_note[r["note"]].append((r["kind"],r["id"]))
    counts=[Counter(kind for kind,_ in items) for items in by_note.values()]
    n=sum(sum(count.values()) for count in counts)
    upper=sum(max(count.values()) for count in counts)
    mixed=sum(len(count)>1 for count in counts)
    result=dict(n=n,distinct_notes=len(counts),ambiguous_notes=mixed,
                deterministic_balanced_accuracy_bound=[upper,n],examples=[])
    for note,items in by_note.items():
        one=next((cid for kind,cid in items if kind=="correct"),None)
        bad=next((cid for kind,cid in items if kind=="swap_both"),None)
        if one and bad:
            result["examples"].append(dict(note=note,correct_id=one,wrong_id=bad))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
