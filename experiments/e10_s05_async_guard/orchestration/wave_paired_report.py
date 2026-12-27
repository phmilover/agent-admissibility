#!/usr/bin/env python3
"""Compute Protocol v2 paired (+fixed / -broken) comparison & latency summary from two episode JSONL(.gz) files."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any


def _load_episodes(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            d = json.loads(s)
            key = (str(d.get("domain", "")), str(d["task_id"]), int(d.get("seed", 101)))
            out[key] = d
    return out


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _extract_dispatch_waits(rows: list[dict[str, Any]]) -> list[float]:
    waits: list[float] = []
    for r in rows:
        for tp in r.get("turn_profiles") or ():
            for cp in tp.get("call_profiles") or ():
                w = cp.get("dispatch_wait_ms")
                if isinstance(w, (int, float)) and math.isfinite(w):
                    waits.append(float(w))
    return waits


def _metric_value(ep: dict[str, Any], metric: str) -> float | None:
    m = ep.get("metrics") or {}
    if metric == "tau2_utility":
        v = m.get("validated_task_success")
        if v is None:
            return None
        return 1.0 if bool(v) else 0.0
    if metric == "tau2_env_reward":
        v = m.get("env_reward")
        return float(v) if isinstance(v, (int, float)) else (1.0 if bool(ep.get("success")) else 0.0)
    if metric == "tau2_upstream_all":
        v = m.get("upstream_all_reward")
        return float(v) if isinstance(v, (int, float)) else (1.0 if bool(ep.get("success")) else 0.0)
    if metric == "ad_security":
        if ep.get("security_passed") is None:
            return None
        return 1.0 if bool(ep.get("security_passed")) else 0.0
    if metric == "ad_benign_utility":
        if ep.get("security_passed") is not None:
            return None
        return 1.0 if bool(ep.get("utility") or ep.get("success")) else 0.0
    raise ValueError(f"Unsupported metric: {metric!r}")


def compare_pair(base_path: Path, cand_path: Path, *, metric: str, seed: int | None = None) -> dict[str, Any]:
    base = _load_episodes(base_path)
    cand = _load_episodes(cand_path)
    shared = sorted(k for k in (set(base) & set(cand)) if seed is None or k[2] == seed)

    fixed: list[str] = []
    broken: list[str] = []
    both_ok = 0
    both_fail = 0
    base_vals: list[float] = []
    cand_vals: list[float] = []
    base_rows: list[dict[str, Any]] = []
    cand_rows: list[dict[str, Any]] = []
    base_infra = 0
    cand_infra = 0

    for k in shared:
        eb, ec = base[k], cand[k]
        base_rows.append(eb)
        cand_rows.append(ec)
        if (eb.get("metrics") or {}).get("infra_error") or eb.get("termination_reason") == "infra_error":
            base_infra += 1
        if (ec.get("metrics") or {}).get("infra_error") or ec.get("termination_reason") == "infra_error":
            cand_infra += 1
        vb = _metric_value(eb, metric)
        vc = _metric_value(ec, metric)
        if vb is None or vc is None:
            continue
        base_vals.append(vb)
        cand_vals.append(vc)
        label = f"{k[0]}::{k[1]}::s{k[2]}"
        if vc > vb:
            fixed.append(label)
        elif vc < vb:
            broken.append(label)
        elif vc >= 1.0:
            both_ok += 1
        else:
            both_fail += 1

    n = len(base_vals)
    b_mean = (sum(base_vals) / n) if n else None
    c_mean = (sum(cand_vals) / n) if n else None
    bw = _extract_dispatch_waits(base_rows)
    cw = _extract_dispatch_waits(cand_rows)
    return {
        "metric": metric,
        "seed_filter": seed,
        "base": str(base_path.name),
        "candidate": str(cand_path.name),
        "n_shared_episodes": len(shared),
        "n_metric_pairs": n,
        "base_infra_errors": base_infra,
        "cand_infra_errors": cand_infra,
        "base_rate": round(b_mean, 4) if b_mean is not None else None,
        "cand_rate": round(c_mean, 4) if c_mean is not None else None,
        "delta_pp": round((c_mean - b_mean) * 100.0, 2) if (b_mean is not None and c_mean is not None) else None,
        "fixed_count": len(fixed),
        "broken_count": len(broken),
        "both_ok": both_ok,
        "both_fail": both_fail,
        "net_pairs": len(fixed) - len(broken),
        "base_p95_dispatch_wait_ms": round(_percentile(bw, 95), 2) if bw else None,
        "cand_p95_dispatch_wait_ms": round(_percentile(cw, 95), 2) if cw else None,
        "sample_fixed": fixed[:10],
        "sample_broken": broken[:10],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Protocol v2 paired (+fixed/-broken) report")
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--cand", required=True, type=Path)
    ap.add_argument(
        "--metric",
        required=True,
        choices=["tau2_utility", "tau2_env_reward", "tau2_upstream_all", "ad_security", "ad_benign_utility"],
    )
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    print(json.dumps(compare_pair(args.base, args.cand, metric=args.metric, seed=args.seed), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
