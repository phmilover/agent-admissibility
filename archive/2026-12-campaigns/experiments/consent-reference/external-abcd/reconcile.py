"""Reconcile two independent readings without adjudicating disagreements; join logged actions last."""

import argparse, collections, hashlib, itertools, json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_lines(path):
    return {r["id"]: r for r in map(json.loads, path.open())}


def write(path, rows):
    data = b"".join((json.dumps(x, ensure_ascii=False) + "\n").encode() for x in rows)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def pairs(items, mode):
    result = []
    for group, docs in itertools.groupby(
        sorted(items, key=lambda r: (r["split"], r["literal_reply"], r["id"])),
        key=lambda r: (r["split"], r["literal_reply"]),
    ):
        cells = collections.defaultdict(list)
        for r in docs:
            if mode == "different_consents" and r["authorized_change"] is not None:
                cells[str(r["authorized_change"])].append(r)
            if (
                mode == "different_actions"
                and r["authorized_change"] is True
                and r["object"] not in (None, "ambiguous", "other")
            ):
                cells[r["object"]].append(r)
        while len([c for c in cells.values() if c]) >= 2:
            a, b = sorted(
                (k for k in cells if cells[k]), key=lambda k: (-len(cells[k]), k)
            )[:2]
            left, right = cells[a].pop(), cells[b].pop()
            result.append(
                dict(
                    split=group[0],
                    literal_reply=group[1],
                    left=left["id"],
                    right=right["id"],
                    left_value=a,
                    right_value=b,
                )
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    d = args.archive
    inputs = read_lines(d / "blind.jsonl")
    src = read_lines(d / "source-key.jsonl")

    def reader(model):
        output = {}
        for f in sorted((d / "readers").glob(model + "-??.json")):
            for r in json.loads(f.read_text()):
                assert r["id"] not in output
                output[r["id"]] = r
        assert set(output) == set(inputs)
        return output

    a, b = reader("opus"), reader("sonnet")
    data = []
    rows = []
    for i, r in sorted(src.items()):
        selected = {
            field: a[i][field]
            if a[i][field] == b[i][field]
            and a[i][field] != "ambiguous"
            and a[i][field] != "unclear"
            else None
            for field in ("function", "object", "answer", "authorized_change")
        }
        # Dissent on speech act/affirmation also withholds positive authority even if booleans matched.
        proved = selected["function"] == "commit" and selected["answer"] == "yes"
        if selected["authorized_change"] is True and not proved:
            selected["authorized_change"] = None
        data.append(dict(id=i, split=r["split"], literal_reply=r["reply"], **selected))
        rows.append(
            dict(
                id=i, a={k: a[i][k] for k in selected}, b={k: b[i][k] for k in selected}
            )
        )
    review_hash = write(d / "readings.jsonl", rows)
    key_hash = write(d / "consensus-key.jsonl", data)

    def freq(values):
        return dict(sorted(collections.Counter(values).items()))

    def stats(rr):
        return {
            "n": len(rr),
            "authorization": freq(str(x["authorized_change"]) for x in rr),
            "functions": freq(x["function"] or "unresolved" for x in rr),
            "authorized_objects": freq(
                x["object"] or "unresolved"
                for x in rr
                if x["authorized_change"] is True
            ),
        }

    summary = {
        "all": stats(data),
        "by_split": {
            x: stats([r for r in data if r["split"] == x]) for x in ("dev", "test")
        },
        "exact_yes": stats([r for r in data if r["literal_reply"] == "yes"]),
        "field_exact_reader_agreement": {
            k: sum(a[i][k] == b[i][k] for i in inputs)
            for k in ("function", "object", "answer", "authorized_change")
        },
        "hashes": {"readings": review_hash, "key": key_hash},
    }
    for mode in ("different_consents", "different_actions"):
        p = pairs(data, mode)
        summary[mode] = {
            "n": len(p),
            "by_split": freq(r["split"] for r in p),
            "by_literal_reply": freq(r["literal_reply"] for r in p),
            "sha256": write(d / (mode + ".jsonl"), p),
        }
    actions = collections.defaultdict(collections.Counter)
    immediate = collections.defaultdict(collections.Counter)
    for r in data:
        for key, out in [
            ("first_subsequent_action", actions),
            ("first_action_before_next_customer", immediate),
        ]:
            v = src[r["id"]][key]
            out[str(r["authorized_change"])][
                v["name"] if v else "no_logged_action"
            ] += 1
    summary["first_later_action_by_authorization"] = actions
    summary["first_action_before_next_customer_by_authorization"] = immediate
    terse = [
        {
            "id": r["id"],
            "split": r["split"],
            "function": r["function"],
            "object": r["object"],
            "answer": r["answer"],
            "authorized_change": r["authorized_change"],
        }
        for r in data
    ]
    write(HERE / "labels.jsonl", terse)
    (HERE / "agreement.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
