#!/usr/bin/env python3
"""Context-safe CLI lookup over the unified hypothesis registry (registry/hypotheses.jsonl).

Designed for AI agents and humans to query 350+ historical hypotheses without loading
archive/ or ideation/ into the context window.

Examples:
  python3 scripts/query_hypotheses.py --stats
  python3 scripts/query_hypotheses.py --id H30
  python3 scripts/query_hypotheses.py --search "barge-in"
  python3 scripts/query_hypotheses.py --status confirmed --kind engineering
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = ROOT / "registry" / "hypotheses.jsonl"


def load_records() -> list[dict]:
    if not REGISTRY_PATH.exists():
        print(f"Registry not found at {REGISTRY_PATH}. Run scripts/build_hypothesis_registry.py", file=sys.stderr)
        sys.exit(1)
    return [json.loads(line) for line in REGISTRY_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_record(rec: dict, terms: list[str]) -> int:
    score = 0
    id_low = rec["id"].lower()
    title_low = rec["title"].lower()
    tags_low = " ".join(rec.get("tags", [])).lower()
    body_low = " ".join([
        rec.get("claim", ""),
        rec.get("mechanism", ""),
        rec.get("result", ""),
        rec.get("takeaway", ""),
        rec.get("promoted_to", ""),
    ]).lower()
    for t in terms:
        if t == id_low:
            score += 100
        elif t in id_low:
            score += 40
        if t in title_low:
            score += 20
        if t in tags_low:
            score += 15
        if t in body_low:
            score += 5
    return score


def format_card(r: dict) -> str:
    lines = [
        f"[{r['id']}] ({r['era']} | {r['status']} | {r['kind']}) {r['title']}",
    ]
    if r.get("promoted_to"):
        lines.append(f"  Перешла в : {r['promoted_to']}")
    if r.get("claim"):
        lines.append(f"  Гипотеза  : {r['claim']}")
    if r.get("mechanism"):
        lines.append(f"  Механизм  : {r['mechanism']}")
    if r.get("result"):
        lines.append(f"  Результат : {r['result']}")
    if r.get("takeaway"):
        lines.append(f"  Вывод     : {r['takeaway']}")
    if r.get("evidence"):
        lines.append(f"  Файлы     : {', '.join(r['evidence'])}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Query unified hypothesis registry without context bloat.")
    ap.add_argument("--id", help="Exact hypothesis ID (e.g. H30, ARCH-S03-056, PRAG-01, S03-01)")
    ap.add_argument("--search", help="Free-text keyword search across all 350+ hypotheses")
    ap.add_argument("--era", help="Filter by era (e.g. wave4_s04, archive_s03_dec, archive_prag_dec)")
    ap.add_argument("--status", help="Filter by status (confirmed, refuted, promoted, empirical_finding, ...)")
    ap.add_argument("--kind", help="Filter by kind (engineering, mechinterp, ml_or_system, empirical, proposal)")
    ap.add_argument("--tag", help="Filter by tag (e.g. barge-in, crm, mechinterp, logits, verifier)")
    ap.add_argument("--limit", type=int, default=8, help="Max results to print (default: 8 to protect context)")
    ap.add_argument("--stats", action="store_true", help="Print compact summary counts")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    records = load_records()

    if args.stats:
        out = {
            "total": len(records),
            "by_era": dict(Counter(r["era"] for r in records)),
            "by_status": dict(Counter(r["status"] for r in records)),
            "by_kind": dict(Counter(r["kind"] for r in records)),
        }
        if args.json:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            print(f"Total hypotheses: {out['total']}")
            print("By era   :", ", ".join(f"{k}={v}" for k, v in out["by_era"].items()))
            print("By status:", ", ".join(f"{k}={v}" for k, v in out["by_status"].items()))
            print("By kind  :", ", ".join(f"{k}={v}" for k, v in out["by_kind"].items()))
        return

    if args.id:
        target = args.id.strip().lower()
        matches = [r for r in records if r["id"].lower() == target]
        if not matches:
            print(f"Not found: {args.id}", file=sys.stderr)
            sys.exit(1)
        if args.json:
            print(json.dumps(matches[0], ensure_ascii=False, indent=2))
        else:
            print(format_card(matches[0]))
        return

    filtered = records
    if args.era:
        filtered = [r for r in filtered if args.era.lower() in r["era"].lower()]
    if args.status:
        filtered = [r for r in filtered if r["status"].lower() == args.status.lower()]
    if args.kind:
        filtered = [r for r in filtered if r["kind"].lower() == args.kind.lower()]
    if args.tag:
        filtered = [r for r in filtered if args.tag.lower() in [t.lower() for t in r.get("tags", [])]]

    if args.search:
        terms = [t.strip().lower() for t in args.search.split() if t.strip()]
        scored = [(score_record(r, terms), r) for r in filtered]
        scored = [x for x in scored if x[0] > 0]
        scored.sort(key=lambda x: (-x[0], x[1]["id"]))
        total_hits = len(scored)
        results = [r for _, r in scored[: args.limit]]
    else:
        total_hits = len(filtered)
        results = filtered[: args.limit]

    if args.json:
        print(json.dumps({"total_hits": total_hits, "returned": len(results), "results": results}, ensure_ascii=False, indent=2))
        return

    print(f"Found {total_hits} matching hypotheses (showing {len(results)}):\n")
    for r in results:
        print(format_card(r))
        print()


if __name__ == "__main__":
    main()
