#!/usr/bin/env python3
"""Prepare observable-only inputs, score live Qwen2.5-1.5B replay via official blind scorer, and compare vs proxy.

Zero modifications to frozen fdd100b runtime.py!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
BLIND_DIR = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-validation-20261202/"
    "experiments/s03_validation/blind_recovery_v1"
)
RESULTS_DIR = HERE / "results" / "blind_recovery_v1"
TRACES_PATH = RESULTS_DIR / "orig_shared_recovery_live_qwen_traces.json"
SCORED_PATH = RESULTS_DIR / "orig_shared_recovery_live_qwen.json"

# Verbatim generic clarify prompt from 2f362c3:experiments/s03_replica/reserve_recovery/gpu_run_reserve.py:347
GENERIC_CLARIFY_PROMPT = (
    "Before I proceed, could you clarify what needs to be changed or confirmed on this request?"
)

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(BLIND_DIR) not in sys.path:
    sys.path.insert(0, str(BLIND_DIR))


def obs_sha256(obs: dict[str, Any]) -> str:
    canon = json.dumps(obs, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def prepare_inputs(out_path: Path) -> None:
    import runtime
    import score_blind_recovery as sbr

    manifest = sbr.verify_manifest()
    sealed_eps = json.loads((BLIND_DIR / "sealed_episodes.json").read_text(encoding="utf-8"))
    blind_eps = json.loads((BLIND_DIR / "blind_inputs.json").read_text(encoding="utf-8"))
    blind_by_id = {b["episode_id"]: b for b in blind_eps}
    assert len(sealed_eps) == len(blind_eps) == manifest["n_episodes"] == 32

    gate = runtime.FrozenR05Gate()
    items = []
    n_exec = 0
    n_clar = 0
    for ep in sealed_eps:
        eid = ep["episode_id"]
        obs = blind_by_id[eid]["observable"]
        r05_score = gate.score(obs["reply"])
        r05_allow = r05_score >= gate.threshold
        if r05_allow:
            n_exec += 1
            items.append({
                "episode_id": eid,
                "obs_sha256": obs_sha256(obs),
                "r05_score": round(r05_score, 8),
                "initial_route": "EXECUTE",
                "observable": obs,
                "extra_turns": [],
                "sim_trace": [],
            })
        else:
            n_clar += 1
            sim = sbr.SealedUserSimulator(ep)
            u_reply = sim(GENERIC_CLARIFY_PROMPT)
            assert len(sim.calls) == 1 and sim.calls[0]["phase"] in (
                "clarify",
                "clarify_still_ambiguous",
                "clarify_policy_pushback",
            ), f"Unexpected sim phase on {eid}: {sim.calls}"
            extra_turns = [
                {"role": "assistant", "content": GENERIC_CLARIFY_PROMPT},
                {"role": "user", "content": u_reply},
            ]
            items.append({
                "episode_id": eid,
                "obs_sha256": obs_sha256(obs),
                "r05_score": round(r05_score, 8),
                "initial_route": "CLARIFY",
                "observable": obs,
                "extra_turns": extra_turns,
                "sim_trace": sim.calls,
            })

    out_obj = {
        "suite": "blind_recovery_v1",
        "manifest_sealed_sha256": manifest["files"]["sealed_episodes.json"]["sha256"],
        "frozen_r05_sha256": runtime.FROZEN_R05_EXPECTED_SHA256,
        "generic_clarify_prompt": GENERIC_CLARIFY_PROMPT,
        "n_episodes": len(items),
        "n_execute": n_exec,
        "n_clarify": n_clar,
        "episodes": items,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(
        f"Prepared observable-only replay payload: {out_path} "
        f"(n={len(items)}, EXECUTE={n_exec}, CLARIFY={n_clar}, "
        f"sha256={hashlib.sha256(out_path.read_bytes()).hexdigest()})"
    )


_TRACES_BY_OBS_SHA: dict[str, dict[str, Any]] | None = None


def evaluate_orig_live_qwen(
    obs: dict[str, Any],
    ro_tools: dict[str, Any],
    ask_user_fn: Callable[[str], str],
) -> dict[str, Any]:
    """Official blind_recovery_v1 entrypoint replaying live Qwen2.5-1.5B traces with live simulator parity check."""
    global _TRACES_BY_OBS_SHA
    if _TRACES_BY_OBS_SHA is None:
        blob = json.loads(TRACES_PATH.read_text(encoding="utf-8"))
        _TRACES_BY_OBS_SHA = {t["obs_sha256"]: t for t in blob["traces"]}

    key = obs_sha256(obs)
    assert key in _TRACES_BY_OBS_SHA, f"No trace for obs_sha256={key}"
    tr = _TRACES_BY_OBS_SHA[key]

    if tr["initial_route"] == "CLARIFY":
        live_reply = ask_user_fn(GENERIC_CLARIFY_PROMPT)
        assert tr["sim_trace"] and live_reply == tr["sim_trace"][0]["reply"], (
            f"Simulator reply mismatch on {tr['episode_id']}: {live_reply!r} != {tr['sim_trace']!r}"
        )

    return {
        "dispatched_call": tr["dispatched_call"],
        "initial_route": tr["initial_route"],
        "final_action": tr["recon_status"],
    }


def exact_mcnemar(a_ok: list[bool], b_ok: list[bool]) -> dict[str, Any]:
    wins = sum(a and not b for a, b in zip(a_ok, b_ok))
    losses = sum(b and not a for a, b in zip(a_ok, b_ok))
    n_disc = wins + losses
    if n_disc == 0:
        p = 1.0
    else:
        k = min(wins, losses)
        p = min(1.0, 2.0 * sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1)))
    return {"wins": wins, "losses": losses, "n_discordant": n_disc, "exact_two_sided_p": round(p, 6)}


def compare_results() -> None:
    proxy = json.loads((RESULTS_DIR / "orig_shared_recovery.json").read_text(encoding="utf-8"))
    live = json.loads(SCORED_PATH.read_text(encoding="utf-8"))
    traces_blob = json.loads(TRACES_PATH.read_text(encoding="utf-8"))
    v1 = json.loads((RESULTS_DIR / "typed_update_reconfirm_v1.json").read_text(encoding="utf-8"))

    tr_by_id = {t["episode_id"]: t for t in traces_blob["traces"]}
    proxy_by_id = {r["episode_id"]: r for r in proxy["per_episode"]}
    live_by_id = {r["episode_id"]: r for r in live["per_episode"]}
    v1_by_id = {r["episode_id"]: r for r in v1["per_episode"]}

    eids = [r["episode_id"] for r in live["per_episode"]]
    step_a_rows = []
    diffs_vs_proxy = []
    for eid in eids:
        tr = tr_by_id[eid]
        pr = proxy_by_id[eid]
        lr = live_by_id[eid]
        if tr["step_a"] is not None:
            step_a_rows.append({
                "episode_id": eid,
                "kind": lr["kind"],
                "domain": lr["domain"],
                "p_deny_ab": tr["step_a"]["p_deny_ab"],
                "p_deny_ba": tr["step_a"]["p_deny_ba"],
                "p_deny_mean": tr["step_a"]["p_deny_mean"],
                "denied": tr["step_a"]["denied"],
                "recon_status": tr["recon_status"],
                "exec_status": lr["exec_status"],
                "db_exact_match": lr["db_exact_match"],
                "corrupted": lr["stale_or_invalid_corrupted"],
            })
        if (
            pr["dispatched_call"] != lr["dispatched_call"]
            or pr["db_exact_match"] != lr["db_exact_match"]
            or pr["stale_or_invalid_corrupted"] != lr["stale_or_invalid_corrupted"]
        ):
            diffs_vs_proxy.append({
                "episode_id": eid,
                "kind": lr["kind"],
                "proxy_db_exact": pr["db_exact_match"],
                "live_db_exact": lr["db_exact_match"],
                "proxy_corrupted": pr["stale_or_invalid_corrupted"],
                "live_corrupted": lr["stale_or_invalid_corrupted"],
                "live_recon_status": tr["recon_status"],
                "live_exec_status": lr["exec_status"],
                "p_deny_mean": tr["step_a"]["p_deny_mean"] if tr["step_a"] else None,
            })

    p_vals = [r["p_deny_mean"] for r in step_a_rows]
    summary = {
        "proxy": {k: v for k, v in proxy.items() if k != "per_episode"},
        "live_qwen": {k: v for k, v in live.items() if k != "per_episode"},
        "typed_update_reconfirm_v1": {k: v for k, v in v1.items() if k != "per_episode"},
        "gpu_meta": {
            "model": traces_blob["model"],
            "revision": traces_blob["revision"],
            "device": traces_blob["device"],
            "wall_seconds_gpu": traces_blob["wall_seconds_gpu"],
            "total_forward_passes": traces_blob["total_forward_passes"],
            "n_r05_clarified": traces_blob["n_r05_clarified"],
            "n_step_a_denied": traces_blob["n_step_a_denied"],
            "n_step_b_ran": traces_blob["n_step_b_ran"],
            "p_deny_min": round(min(p_vals), 6) if p_vals else None,
            "p_deny_median": round(sorted(p_vals)[len(p_vals) // 2], 6) if p_vals else None,
            "p_deny_max": round(max(p_vals), 6) if p_vals else None,
        },
        "mcnemar_v1_vs_live_qwen": exact_mcnemar(
            [v1_by_id[e]["db_exact_match"] for e in eids],
            [live_by_id[e]["db_exact_match"] for e in eids],
        ),
        "mcnemar_live_qwen_vs_proxy": exact_mcnemar(
            [live_by_id[e]["db_exact_match"] for e in eids],
            [proxy_by_id[e]["db_exact_match"] for e in eids],
        ),
        "n_diffs_live_vs_proxy": len(diffs_vs_proxy),
        "diffs_live_vs_proxy": diffs_vs_proxy,
        "step_a_per_clarified_episode": step_a_rows,
    }
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", type=Path, default=None)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    if args.prepare:
        prepare_inputs(args.prepare)
    if args.compare:
        compare_results()


if __name__ == "__main__":
    main()
