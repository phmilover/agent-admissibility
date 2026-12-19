"""Tests for the unified progressive-disclosure hypothesis registry."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY_DIR = ROOT / "registry"


def test_registry_files_exist_and_index_is_compact() -> None:
    index_path = REGISTRY_DIR / "INDEX.md"
    jsonl_path = REGISTRY_DIR / "hypotheses.jsonl"
    tsv_path = REGISTRY_DIR / "hypotheses.tsv"

    assert index_path.exists(), "registry/INDEX.md missing"
    assert jsonl_path.exists(), "registry/hypotheses.jsonl missing"
    assert tsv_path.exists(), "registry/hypotheses.tsv missing"

    # Guard progressive disclosure: INDEX.md must stay compact (< 8 KB)
    assert index_path.stat().st_size <= 8192, f"INDEX.md too large: {index_path.stat().st_size} bytes"


def test_registry_completeness_and_schema() -> None:
    lines = [
        line
        for line in (REGISTRY_DIR / "hypotheses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) >= 350, f"Expected >= 350 unified hypotheses, got {len(lines)}"

    records = [json.loads(line) for line in lines]
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids)), "Duplicate hypothesis IDs in registry/hypotheses.jsonl"

    required = {"id", "era", "kind", "status", "title", "claim", "mechanism", "result", "evidence", "tags"}
    for r in records:
        missing = required - set(r.keys())
        assert not missing, f"Record {r.get('id')} missing keys: {missing}"
        assert isinstance(r["evidence"], list) and len(r["evidence"]) >= 1

    # All 34 formal H01..H34 cards must be present
    id_set = set(ids)
    for i in range(1, 35):
        assert f"H{i:02d}" in id_set, f"Formal hypothesis H{i:02d} missing from registry"

    # Key archived winners & findings must be present
    assert "ARCH-S03-056" in id_set
    assert "PRAG-01" in id_set
    assert "S02-01" in id_set
    assert "S03-01" in id_set


def test_query_cli_lookup_and_search() -> None:
    # Exact ID lookup
    res_id = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "query_hypotheses.py"), "--id", "H30", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    obj = json.loads(res_id.stdout)
    assert obj["id"] == "H30"
    assert obj["status"] == "confirmed"

    # Keyword search with context-safe limit
    res_search = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "query_hypotheses.py"), "--search", "barge-in", "--limit", "5", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res_search.stdout)
    assert payload["total_hits"] >= 2
    assert len(payload["results"]) <= 5
    returned_ids = {r["id"] for r in payload["results"]}
    assert "H30" in returned_ids
