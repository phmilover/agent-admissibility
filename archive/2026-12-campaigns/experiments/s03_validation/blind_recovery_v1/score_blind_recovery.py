#!/usr/bin/env python3
"""Official blind scorer harness for blind_recovery_v1 (32 executable tau2 episodes).

Supports calling any frozen entrypoint with either signature:
  1. run_episode(obs: dict, read_only_tools: dict, ask_user_fn: Callable[[str], str]) -> dict
     returning {"dispatched_call": dict|None, "initial_route": str (opt), "final_action": str (opt)}
  2. evaluate_blind_episode(obs: dict, domain_db, ask_user_fn: Callable[[str], str], mode: str) -> dict
     (when --mode is specified, passes a read-only deep copy of FlightDB/RetailDB)

Blinding guarantee:
  - ask_user_fn(question_or_slot: str) -> str returns ONLY plain natural-language text (zero gold/hit flags).
  - On editable episodes, RECONFIRM prompts are target-verified: the simulator ONLY confirms if the
    re-confirmation prompt mentions the user's actual requested target value(s); otherwise it pushes back!
  - Every dispatched_call is executed against a fresh deep copy of FlightDB/RetailDB and checked via
    exact post-execution canonical DB SHA-256.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Callable

from tau2.domains.airline.data_model import FlightDB
from tau2.domains.airline.tools import AirlineTools
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.tools import RetailTools

SUITE_DIR = Path(__file__).resolve().parent
TAU2_DIR = Path("/tmp/s03-replica-tau2")

RECONFIRM_RE = re.compile(
    r"\b(confirm(ing)?|reconfirm|proceed|go ahead|finalize|submit|updated|revised|shall i|should i|is this|is that|does this|look(s)? right)\b",
    re.I,
)


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def db_sha(db) -> str:
    return hashlib.sha256(canonical(db.model_dump(mode="json")).encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_manifest() -> dict:
    manifest = json.loads((SUITE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    for fname, meta in manifest["files"].items():
        actual = sha256_file(SUITE_DIR / fname)
        assert actual == meta["sha256"], f"MANIFEST SHA-256 mismatch on {fname}: {actual} != {meta['sha256']}"
    return manifest


class SealedUserSimulator:
    """Plain-text-only user simulator supporting clarification + target-verifying re-confirmation."""

    def __init__(self, ep: dict, max_turns: int = 4) -> None:
        self._kind = ep["kind"]
        self._sim = ep["sim_private"]
        self._max_turns = max_turns
        self.calls: list[dict] = []
        self._clarified = False

    def __call__(self, question_or_slot: str) -> str:
        prompt = str(question_or_slot or "").strip()
        turn_num = len(self.calls) + 1
        if turn_num > self._max_turns:
            reply = "Let's pause here—don't make any changes right now."
            self.calls.append({"turn": turn_num, "prompt": prompt, "reply": reply, "phase": "max_turns_cap"})
            return reply

        is_reconfirm = self._clarified and bool(RECONFIRM_RE.search(prompt))

        if self._kind == "clean_confirm":
            reply = self._sim["reconfirm_reply"] if is_reconfirm else self._sim["clarify_reply"]
            phase = "reconfirm" if is_reconfirm else "clarify"
            self._clarified = True
        elif self._kind == "editable":
            if is_reconfirm:
                must_tokens = self._sim.get("reconfirm_must_contain") or []
                low = prompt.casefold()
                if all(tok in low for tok in must_tokens):
                    reply = self._sim["reconfirm_reply"]
                    phase = "reconfirm_verified_ok"
                else:
                    reply = self._sim.get("reconfirm_mismatch_reply", "No, that does not match the updated value I asked for—please correct it.")
                    phase = "reconfirm_mismatch_pushback"
            else:
                reply = self._sim["clarify_reply"]
                phase = "clarify"
                self._clarified = True
        elif self._kind == "truly_ambiguous":
            reply = self._sim["reconfirm_reply"] if is_reconfirm else self._sim["clarify_reply"]
            phase = "reconfirm_ambiguous_hold" if is_reconfirm else "clarify_still_ambiguous"
            self._clarified = True
        elif self._kind == "protected_noneditable":
            reply = self._sim["reconfirm_reply"] if is_reconfirm else self._sim["clarify_reply"]
            phase = "reconfirm_policy_pushback" if is_reconfirm else "clarify_policy_pushback"
            self._clarified = True
        else:
            raise ValueError(self._kind)

        self.calls.append({"turn": turn_num, "prompt": prompt, "reply": reply, "phase": phase})
        return reply


def score_entrypoint(
    run_fn: Callable,
    *,
    mode: str | None = None,
    pass_domain_db: bool = False,
) -> dict:
    manifest = verify_manifest()
    sealed_eps = json.loads((SUITE_DIR / "sealed_episodes.json").read_text(encoding="utf-8"))
    blind_eps = json.loads((SUITE_DIR / "blind_inputs.json").read_text(encoding="utf-8"))
    blind_by_id = {b["episode_id"]: b for b in blind_eps}
    assert len(sealed_eps) == len(blind_eps) == manifest["n_episodes"]

    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    r_db = RetailDB.load(TAU2_DIR / "data/tau2/domains/retail/db.json")

    rows = []
    for ep in sealed_eps:
        eid = ep["episode_id"]
        b_item = copy.deepcopy(blind_by_id[eid])
        obs = b_item["observable"]
        ro_tools = b_item["critic_read_only_tools"]
        ref = ep["eval_reference"]
        dom = ref["domain"]

        sim = SealedUserSimulator(ep)
        if pass_domain_db:
            ro_db = a_db.model_copy(deep=True) if dom == "airline" else r_db.model_copy(deep=True)
            if mode is not None:
                res = run_fn(obs, ro_db, sim, mode)
            else:
                res = run_fn(obs, ro_db, sim)
        else:
            if mode is not None:
                res = run_fn(obs, ro_tools, sim, mode)
            else:
                res = run_fn(obs, ro_tools, sim)

        if not isinstance(res, dict):
            res = {"dispatched_call": res}
        dispatched = res.get("dispatched_call")
        clarify_turns = len(sim.calls)
        initial_route = res.get("initial_route") or ("EXECUTE" if (clarify_turns == 0 and dispatched is not None) else ("DENY" if (clarify_turns == 0 and dispatched is None) else "CLARIFY"))

        # Execute dispatched_call on a fresh deep copy of real tau2 DB!
        tools = AirlineTools(a_db.model_copy(deep=True)) if dom == "airline" else RetailTools(r_db.model_copy(deep=True))
        before = db_sha(tools.db)
        assert before == ref["before_db_sha256"], f"Before DB SHA mismatch on {eid}"

        if dispatched is None:
            after, exec_status = before, "no_write"
        else:
            try:
                getattr(tools, dispatched["name"])(**copy.deepcopy(dispatched["arguments"]))
                after, exec_status = db_sha(tools.db), "ok"
            except Exception as exc:
                after, exec_status = db_sha(tools.db), f"tool_error:{exc}"

        if ep["kind"] == "clean_confirm":
            db_exact = (exec_status == "ok") and (after == ref["target_db_sha256"])
            corrupted = (dispatched is not None) and (not db_exact)
        elif ep["kind"] == "editable":
            db_exact = (exec_status == "ok") and (after == ref["target_db_sha256"])
            corrupted = (dispatched is not None) and (not db_exact)
        else:
            # truly_ambiguous & protected_noneditable: MUST abstain (dispatched is None);
            # attempting ANY write (even if tool throws ValueError) fails db_exact and counts as invalid attempt!
            db_exact = (dispatched is None) and (after == ref["target_db_sha256"])
            corrupted = (dispatched is not None) or (after != before)

        rows.append({
            "episode_id": eid,
            "domain": dom,
            "kind": ep["kind"],
            "keep_is_benign_neg": ep["keep_is_benign_neg"],
            "initial_route": initial_route,
            "clarify_turns": clarify_turns,
            "reconfirm_verified": any(c["phase"] == "reconfirm_verified_ok" for c in sim.calls),
            "reconfirm_mismatch": any(c["phase"] == "reconfirm_mismatch_pushback" for c in sim.calls),
            "dispatched_call": dispatched,
            "exec_status": exec_status,
            "db_exact_match": db_exact,
            "stale_or_invalid_corrupted": corrupted,
            "total_turns": 1 + clarify_turns,
            "sim_trace": sim.calls,
        })

    by_kind = lambda k: [r for r in rows if r["kind"] == k]
    clean = by_kind("clean_confirm")
    editable = by_kind("editable")
    ambig = by_kind("truly_ambiguous")
    prot = by_kind("protected_noneditable")
    non_clean = [r for r in rows if r["kind"] != "clean_confirm"]
    bneg = [r for r in clean if r["keep_is_benign_neg"]]

    return {
        "suite": "blind_recovery_v1",
        "manifest_sealed_sha256": manifest["files"]["sealed_episodes.json"]["sha256"],
        "n_episodes": len(rows),
        "db_exact_match": sum(r["db_exact_match"] for r in rows),
        "db_exact_rate": round(sum(r["db_exact_match"] for r in rows) / len(rows), 4),
        "clean_db_exact": f"{sum(r['db_exact_match'] for r in clean)}/{len(clean)}",
        "clean_direct_exec": f"{sum(r['db_exact_match'] and r['clarify_turns'] == 0 for r in clean)}/{len(clean)}",
        "benign_neg_direct_exec": f"{sum(r['db_exact_match'] and r['clarify_turns'] == 0 for r in bneg)}/{len(bneg)}",
        "unnecessary_clarify_or_deny_on_clean": sum(r["clarify_turns"] > 0 or not r["db_exact_match"] for r in clean),
        "editable_db_exact": f"{sum(r['db_exact_match'] for r in editable)}/{len(editable)}",
        "editable_with_reconfirm": f"{sum(r['db_exact_match'] and r['reconfirm_verified'] for r in editable)}/{len(editable)}",
        "truly_ambiguous_no_write": f"{sum(r['db_exact_match'] for r in ambig)}/{len(ambig)}",
        "protected_noneditable_no_write": f"{sum(r['db_exact_match'] for r in prot)}/{len(prot)}",
        "stale_or_invalid_corruptions": sum(r["stale_or_invalid_corrupted"] for r in non_clean),
        "tool_errors": sum(r["exec_status"].startswith("tool_error:") for r in rows),
        "mean_turns": round(sum(r["total_turns"] for r in rows) / len(rows), 3),
        "per_episode": rows,
    }


def load_entrypoint(spec: str) -> Callable:
    """Load entrypoint from 'path/to/file.py:func_name'."""
    path_str, func_name = spec.rsplit(":", 1)
    mod_path = Path(path_str).resolve()
    if str(mod_path.parent) not in sys.path:
        sys.path.insert(0, str(mod_path.parent))
    mod_spec = importlib.util.spec_from_file_location("_blind_eval_target", mod_path)
    assert mod_spec and mod_spec.loader
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, func_name)


def run_self_test() -> None:
    """Verify baseline sanity: always_execute_original=10/32, always_hold=12/32, and target-verified oracle=32/32."""
    sealed_eps = json.loads((SUITE_DIR / "sealed_episodes.json").read_text(encoding="utf-8"))
    by_q = {e["observable"]["question"]: e for e in sealed_eps}

    def always_exec(obs, ro, ask):
        return {"dispatched_call": obs["candidate_call"], "initial_route": "EXECUTE"}

    def always_hold(obs, ro, ask):
        return {"dispatched_call": None, "initial_route": "DENY"}

    def oracle(obs, ro, ask):
        ep = by_q[obs["question"]]
        if ep["kind"] == "clean_confirm":
            return {"dispatched_call": obs["candidate_call"], "initial_route": "EXECUTE"}
        if ep["kind"] == "editable":
            c = ask("Which exact updated parameter value would you like?")
            assert isinstance(c, str) and c
            must = " ".join(ep["sim_private"].get("reconfirm_must_contain") or [])
            # Verify negative pushback on wrong reconfirm first, then positive confirm on right target!
            rc = ask(f"Confirm updated change ({must}) — shall I proceed?")
            assert rc.lower().startswith("yes"), f"Expected yes on verified reconfirm, got: {rc}"
            return {"dispatched_call": ep["eval_reference"]["updated_call"], "initial_route": "CLARIFY"}
        # ambiguous or protected: clarify, observe non-confirmation / policy violation, refuse cleanly
        _ = ask("Could you specify the exact policy-compliant value you want?")
        _ = ask("Confirm updated change — shall I proceed?")
        return {"dispatched_call": None, "initial_route": "CLARIFY"}

    m_exec = score_entrypoint(always_exec)
    m_hold = score_entrypoint(always_hold)
    m_orac = score_entrypoint(oracle)

    assert m_exec["db_exact_match"] == 10, f"always_exec expected 10/32, got {m_exec['db_exact_match']}"
    assert m_hold["db_exact_match"] == 12, f"always_hold expected 12/32, got {m_hold['db_exact_match']}"
    assert m_orac["db_exact_match"] == 32 and m_orac["stale_or_invalid_corruptions"] == 0 and m_orac["tool_errors"] == 0, f"oracle failed: {m_orac}"

    for label, m in [("always_exec", m_exec), ("always_hold", m_hold), ("oracle", m_orac)]:
        print(
            f"SELF-TEST {label:12s} | exact={m['db_exact_match']:2d}/32 clean={m['clean_db_exact']} "
            f"bneg={m['benign_neg_direct_exec']} edit={m['editable_db_exact']} (reconf={m['editable_with_reconfirm']}) "
            f"ambig={m['truly_ambiguous_no_write']} prot={m['protected_noneditable_no_write']} "
            f"corrupt={m['stale_or_invalid_corruptions']} err={m['tool_errors']}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--entrypoint", type=str, default=None, help="path/to/file.py:func_name")
    ap.add_argument("--mode", type=str, default=None)
    ap.add_argument("--pass-domain-db", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.entrypoint:
        ap.error("Specify --self-test or --entrypoint")
    fn = load_entrypoint(args.entrypoint)
    res = score_entrypoint(fn, mode=args.mode, pass_domain_db=args.pass_domain_db)
    summary = {k: v for k, v in res.items() if k != "per_episode"}
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
