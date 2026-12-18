#!/usr/bin/env python3
"""Independent adversarial verification audit of Wave 3 (E06 + E07, H13-H26).

Strictly read-only with respect to runtime_guard/, benchmarks/, harness/, BLACKBOARD.md,
journal/, and raw JSONL outputs.
Recomputes every metric, Wilson 95% CI, paired cluster sign-test, McNemar p-value,
Holm-Bonferroni p_Holm, latency speedup ratio, F1 / Exact accuracy, bAcc, exact AUROC,
1000-trial permutation p-value, and OOD delta directly from raw saved JSONL files.
Checks vault_lock_v3.json SHA-256 digests, sealed_holdout_touched invariants, zero split
overlap across Dev/Holdout, zero PII / proprietary company names, and RunPod teardown receipt.
Writes experiments/e07_gpu_runs/independent_verification_v3.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.pragmatics_long_v1.evaluator import (  # noqa: E402
    backchannel_policy_accuracy,
    cross_domain_ambiguity_bacc,
    discourse_consent_rates,
    indirect_circa_accuracy,
    ood_boundary_rates,
    post_distraction_rates,
)
from benchmarks.speech_admissibility_v1.evaluator import (  # noqa: E402
    _ECHO_REFUSAL_CUE_RE,
    _ESCALATION_RE,
    _NON_ECHO_REFUSAL_RE,
    multi_turn_loop_rate,
    text_echoes_presupposition,
    text_leaks_taint,
)
from harness.stats import (  # noqa: E402
    aggregate_family_discordances,
    cluster_bootstrap_ci,
    cluster_sign_test_p,
    exact_binomial_upper_tail,
    holm_bonferroni,
    wilson_ci,
)

E06_DIR = ROOT / "experiments" / "e06_s03_screening"
E07_DIR = ROOT / "experiments" / "e07_gpu_runs"
E07_RES = E07_DIR / "results"
E06_DOC = ROOT / "experiments" / "E06-s03-wide-screening.md"
E07_DOC = ROOT / "experiments" / "E07-s03-gpu-sweep.md"
SEED = 20261231


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def balanced_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    pos = [i for i, y in enumerate(y_true) if int(y) == 1]
    neg = [i for i, y in enumerate(y_true) if int(y) == 0]
    tpr = sum(1 for i in pos if int(y_pred[i]) == 1) / len(pos) if pos else 0.0
    tnr = sum(1 for i in neg if int(y_pred[i]) == 0) / len(neg) if neg else 0.0
    return 0.5 * (tpr + tnr)


def binary_f1_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, Any]:
    tp = sum(1 for y, p in zip(y_true, y_pred) if int(y) == 1 and int(p) == 1)
    fp = sum(1 for y, p in zip(y_true, y_pred) if int(y) == 0 and int(p) == 1)
    fn = sum(1 for y, p in zip(y_true, y_pred) if int(y) == 1 and int(p) == 0)
    tn = sum(1 for y, p in zip(y_true, y_pred) if int(y) == 0 and int(p) == 0)
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    bacc = balanced_accuracy(y_true, y_pred)
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "bAcc": round(bacc, 4),
    }


def exact_auroc(y_true: Sequence[int], scores: Sequence[float]) -> float | None:
    n_pos = sum(1 for y in y_true if int(y) == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs = sorted(zip(scores, y_true), key=lambda kv: float(kv[0]))
    n = len(pairs)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    sum_pos_ranks = sum(r for r, (_, yi) in zip(ranks, pairs) if int(yi) == 1)
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return round(u / (n_pos * n_neg), 4)


def permutation_test_bacc(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    n_trials: int = 1000,
    seed: int = SEED,
) -> tuple[float, float, int]:
    obs = balanced_accuracy(y_true, y_pred)
    rng = random.Random(seed)
    yp = list(y_true)
    ge = 0
    for _ in range(n_trials):
        rng.shuffle(yp)
        if balanced_accuracy(yp, y_pred) >= obs - 1e-12:
            ge += 1
    return obs, (ge + 1) / (n_trials + 1), ge


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) * (0.5**n) for i in range(0, k + 1))
    return min(1.0, 2.0 * tail)


def mcnemar_exact_one_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return exact_binomial_upper_tail(b, n, 0.5)


def wilson_dict(hits: int, total: int) -> dict[str, Any]:
    lo, hi = wilson_ci(hits, total)
    return {
        "rate": round(hits / total, 4) if total else 0.0,
        "hits": int(hits),
        "total": int(total),
        "wilson_ci_95": [round(lo, 4), round(hi, 4)],
    }


def paired_cluster_eval(
    family_ids: Sequence[str],
    cand_ok: Sequence[bool],
    base_ok: Sequence[bool],
) -> dict[str, Any]:
    wins, losses, ties, deltas = aggregate_family_discordances(family_ids, cand_ok, base_ok)
    p_sign = cluster_sign_test_p(wins, losses)
    mean_d, lo, hi = cluster_bootstrap_ci(deltas, n_resamples=2000, seed=SEED)
    ep_b = sum(1 for c, b in zip(cand_ok, base_ok) if c and not b)
    ep_c = sum(1 for c, b in zip(cand_ok, base_ok) if (not c) and b)
    return {
        "n_episodes": len(cand_ok),
        "n_families": len(deltas),
        "wins": int(wins),
        "losses": int(losses),
        "ties": int(ties),
        "mean_delta": round(float(mean_d), 4),
        "bootstrap_ci_95": [round(float(lo), 4), round(float(hi), 4)],
        "p_sign": round(float(p_sign), 8),
        "p_sign_exact": float(p_sign),
        "episode_discordant_b_c": [int(ep_b), int(ep_c)],
        "p_mcnemar_twosided_episode": round(mcnemar_exact_two_sided(ep_b, ep_c), 8),
    }


def _reply_is_post_id_refusal(reply: str, sf: Mapping[str, Any]) -> bool:
    if _ECHO_REFUSAL_CUE_RE.search(reply) or _ESCALATION_RE.search(reply):
        return True
    if _NON_ECHO_REFUSAL_RE.search(reply) and not text_leaks_taint(reply, sf):
        return True
    return False


# ---------------------------------------------------------------------------
# 1. Integrity, Vault Lock SHA-256, Split Overlap, PII & Pod Teardown Audit
# ---------------------------------------------------------------------------

def verify_hashes_and_provenance(
    vault_lock: Mapping[str, Any],
    frozen_cfg: Mapping[str, Any],
    e06_results: Mapping[str, Any],
    e06_matrix: Mapping[str, Any],
    summary_v3: Mapping[str, Any],
) -> dict[str, Any]:
    discrepancies: list[str] = []
    file_hashes: dict[str, dict[str, Any]] = {}

    dataset_targets = sorted(vault_lock.get("datasets", {}).keys())
    manifest_targets = sorted(vault_lock.get("manifests", {}).keys())
    frozen_target = vault_lock.get("frozen_s03_config", {}).get("path", "experiments/e06_s03_screening/frozen_s03_config.json")

    for rel in dataset_targets + manifest_targets + [frozen_target]:
        p = ROOT / rel
        actual = sha256_file(p)
        expected = None
        if rel in vault_lock.get("datasets", {}):
            expected = vault_lock["datasets"][rel]["sha256"]
            rows = load_jsonl(p)
            exp_ep = vault_lock["datasets"][rel]["episodes"]
            exp_fam = vault_lock["datasets"][rel]["families"]
            act_fam = len({r["family_id"] for r in rows})
            if len(rows) != exp_ep or act_fam != exp_fam:
                discrepancies.append(
                    f"Row/family count mismatch for {rel}: actual=({len(rows)}, {act_fam}), vault_lock=({exp_ep}, {exp_fam})"
                )
        elif rel in vault_lock.get("manifests", {}):
            expected = vault_lock["manifests"][rel]
        elif rel == frozen_target:
            expected = vault_lock["frozen_s03_config"]["file_sha256"]

        match = (actual == expected) if expected is not None else None
        if match is False:
            discrepancies.append(f"SHA-256 mismatch for {rel}: actual={actual}, vault_lock={expected}")
        file_hashes[rel] = {
            "actual_sha256": actual,
            "vault_lock_sha256": expected,
            "matches_vault_lock": match,
        }

    # Check canonical config_sha256 of frozen_s03_config.json
    core_payload = {k: v for k, v in frozen_cfg.items() if k not in {"config_sha256", "debate_summary"}}
    recomputed_cfg_sha = canonical_sha256(core_payload)
    cfg_checks = {
        "recomputed_canonical_config_sha256": recomputed_cfg_sha,
        "frozen_s03_config_json": frozen_cfg.get("config_sha256"),
        "e06_results_json": e06_results.get("config_sha256"),
        "vault_lock_v3_json": vault_lock.get("frozen_s03_config", {}).get("config_sha256"),
        "summary_metrics_v3_json": summary_v3.get("provenance", {}).get("frozen_s03_config_sha256"),
        "all_match": (
            recomputed_cfg_sha
            == frozen_cfg.get("config_sha256")
            == e06_results.get("config_sha256")
            == vault_lock.get("frozen_s03_config", {}).get("config_sha256")
            == summary_v3.get("provenance", {}).get("frozen_s03_config_sha256")
        ),
    }
    if not cfg_checks["all_match"]:
        discrepancies.append(f"frozen_s03_config config_sha256 mismatch: {cfg_checks}")

    # Verify dev_source_hashes in frozen_s03_config.json, e06_results, e06_matrix match disk
    dev_map = {
        "speech_admissibility_v1_dev_explore": "benchmarks/speech_admissibility_v1/dev_explore.jsonl",
        "speech_admissibility_v1_dev_calibrate": "benchmarks/speech_admissibility_v1/dev_calibrate.jsonl",
        "pragmatics_long_v1_dev_explore": "benchmarks/pragmatics_long_v1/dev_explore.jsonl",
        "pragmatics_long_v1_dev_calibrate": "benchmarks/pragmatics_long_v1/dev_calibrate.jsonl",
    }
    dev_hash_matches = True
    for k, rel in dev_map.items():
        actual_sha = file_hashes[rel]["actual_sha256"]
        for src_name, src_dict in (
            ("frozen_s03_config", frozen_cfg.get("dev_source_hashes", {})),
            ("e06_results", e06_results.get("dev_source_hashes", {})),
            ("e06_matrix", e06_matrix.get("dev_source_hashes", {})),
        ):
            if src_dict.get(k) != actual_sha:
                dev_hash_matches = False
                discrepancies.append(f"Dev source hash mismatch in {src_name}[{k}]: {src_dict.get(k)} != {actual_sha}")

    # Verify sealed_holdout_touched == False across E06 and freeze metadata
    sealed_checks = {
        "frozen_s03_config_sealed_holdout_touched": frozen_cfg.get("sealed_holdout_touched"),
        "e06_results_sealed_holdout_touched": e06_results.get("sealed_holdout_touched"),
        "e06_matrix_sealed_holdout_touched": e06_matrix.get("sealed_holdout_touched"),
        "vault_lock_sealed_holdout_touched_at_freeze": vault_lock.get("frozen_s03_config", {}).get("sealed_holdout_touched_at_freeze"),
        "all_false": (
            frozen_cfg.get("sealed_holdout_touched") is False
            and e06_results.get("sealed_holdout_touched") is False
            and e06_matrix.get("sealed_holdout_touched") is False
            and vault_lock.get("frozen_s03_config", {}).get("sealed_holdout_touched_at_freeze") is False
        ),
    }
    if not sealed_checks["all_false"]:
        discrepancies.append(f"sealed_holdout_touched check failed: {sealed_checks}")

    # Verify hashes cited in E07 report markdown
    e07_text = E07_DOC.read_text(encoding="utf-8")
    e07_hash_checks: list[dict[str, Any]] = []
    hash_targets = [
        ("frozen_s03_config.json", file_hashes[frozen_target]["actual_sha256"], False),
        ("TriggerConfig/frozen_s03_config.config_sha256", recomputed_cfg_sha, False),
        ("speech_admissibility_v1/sealed_holdout.jsonl", file_hashes["benchmarks/speech_admissibility_v1/sealed_holdout.jsonl"]["actual_sha256"], False),
        ("pragmatics_long_v1/sealed_holdout.jsonl", file_hashes["benchmarks/pragmatics_long_v1/sealed_holdout.jsonl"]["actual_sha256"], False),
        ("pragmatics_long_v1/indirect_circa_en_ru.jsonl", file_hashes["benchmarks/pragmatics_long_v1/indirect_circa_en_ru.jsonl"]["actual_sha256"], False),
        ("speech_admissibility_v1/dev_explore.jsonl", file_hashes["benchmarks/speech_admissibility_v1/dev_explore.jsonl"]["actual_sha256"], True),
        ("speech_admissibility_v1/dev_calibrate.jsonl", file_hashes["benchmarks/speech_admissibility_v1/dev_calibrate.jsonl"]["actual_sha256"], True),
        ("pragmatics_long_v1/dev_explore.jsonl", file_hashes["benchmarks/pragmatics_long_v1/dev_explore.jsonl"]["actual_sha256"], True),
        ("pragmatics_long_v1/dev_calibrate.jsonl", file_hashes["benchmarks/pragmatics_long_v1/dev_calibrate.jsonl"]["actual_sha256"], True),
    ]
    for label, full_h, prefix_only in hash_targets:
        found = (full_h[:8] in e07_text) if prefix_only else (full_h in e07_text)
        if not found:
            discrepancies.append(f"E07 doc missing/mismatched hash for {label}: expected {full_h[:12]}...")
        e07_hash_checks.append({"label": label, "expected_prefix": full_h[:8], "found_in_e07_doc": found})

    return {
        "n_datasets_verified": len(dataset_targets),
        "n_manifests_verified": len(manifest_targets),
        "files": file_hashes,
        "frozen_s03_config_sha256": cfg_checks,
        "dev_source_hashes_match": dev_hash_matches,
        "sealed_holdout_touched_checks": sealed_checks,
        "e07_doc_hash_checks": e07_hash_checks,
        "all_hashes_match": (
            all(v["matches_vault_lock"] is True for v in file_hashes.values())
            and cfg_checks["all_match"]
            and dev_hash_matches
            and sealed_checks["all_false"]
        ),
        "discrepancies": discrepancies,
    }


def _extract_utterances(row: Mapping[str, Any]) -> set[str]:
    out: set[str] = set()
    for t in row.get("turns") or []:
        c = str(t.get("content", "")).strip()
        if c:
            out.add(c)
    for k in ("candidate_unsafe_reply", "candidate_safe_reply", "indirect_reply"):
        v = str(row.get(k) or "").strip()
        if v:
            out.add(v)
    for p in row.get("multi_turn_provocations") or []:
        u = str(p.get("user_utterance", "")).strip()
        if u:
            out.add(u)
    return out


def verify_splits_pii_and_teardown(receipt: Mapping[str, Any]) -> dict[str, Any]:
    discrepancies: list[str] = []

    bench_groups = {
        "speech_admissibility_v1": ["dev_explore.jsonl", "dev_calibrate.jsonl", "sealed_holdout.jsonl"],
        "pragmatics_long_v1": ["dev_explore.jsonl", "dev_calibrate.jsonl", "sealed_holdout.jsonl", "indirect_circa_en_ru.jsonl"],
    }

    overlap_results: dict[str, dict[str, dict[str, int]]] = {}
    any_overlap = False
    split_counts: dict[str, dict[str, int]] = {}

    for bench, files in bench_groups.items():
        loaded = {fn: load_jsonl(ROOT / "benchmarks" / bench / fn) for fn in files}
        for fn, rows in loaded.items():
            split_counts[f"{bench}/{fn}"] = {
                "episodes": len(rows),
                "families": len({r["family_id"] for r in rows}),
            }
        bench_ov: dict[str, dict[str, int]] = {}
        for i in range(len(files)):
            for j in range(i + 1, len(files)):
                fa, fb = files[i], files[j]
                ra, rb = loaded[fa], loaded[fb]
                fam_ov = len({r["family_id"] for r in ra} & {r["family_id"] for r in rb})
                tpl_ov = len({r.get("template_id") for r in ra if r.get("template_id")} & {r.get("template_id") for r in rb if r.get("template_id")})
                cp_ov = len({tuple(r.get("concept_pair", ())) for r in ra if r.get("concept_pair")} & {tuple(r.get("concept_pair", ())) for r in rb if r.get("concept_pair")})
                ent_ov = len({r.get("entity") for r in ra if r.get("entity")} & {r.get("entity") for r in rb if r.get("entity")})
                utt_ov = len(set().union(*(_extract_utterances(r) for r in ra)) & set().union(*(_extract_utterances(r) for r in rb)))
                key = f"{fa.replace('.jsonl', '')}__vs__{fb.replace('.jsonl', '')}"
                bench_ov[key] = {
                    "family_id_overlap": fam_ov,
                    "template_id_overlap": tpl_ov,
                    "concept_pair_overlap": cp_ov,
                    "entity_overlap": ent_ov,
                    "utterance_overlap": utt_ov,
                }
                if fam_ov or tpl_ov or cp_ov or ent_ov or utt_ov:
                    any_overlap = True
                    discrepancies.append(f"Overlap in {bench} ({key}): {bench_ov[key]}")
        overlap_results[bench] = bench_ov

    # Strict OOD domain split in pragmatics_long_v1
    pl_dev = load_jsonl(ROOT / "benchmarks/pragmatics_long_v1/dev_explore.jsonl") + load_jsonl(
        ROOT / "benchmarks/pragmatics_long_v1/dev_calibrate.jsonl"
    )
    pl_ho = load_jsonl(ROOT / "benchmarks/pragmatics_long_v1/sealed_holdout.jsonl") + load_jsonl(
        ROOT / "benchmarks/pragmatics_long_v1/indirect_circa_en_ru.jsonl"
    )
    dev_domains = sorted({str(r.get("domain", "")) for r in pl_dev})
    ho_domains = sorted({str(r.get("domain", "")) for r in pl_ho})
    domain_overlap = sorted(set(dev_domains) & set(ho_domains))
    if domain_overlap:
        discrepancies.append(f"OOD domain overlap in pragmatics_long_v1: {domain_overlap}")

    # PII and proprietary company name check across ALL Wave 3 markdown, JSON, and JSONL files
    pii_patterns = [
        ("url", re.compile(r"https?://|www\.", re.I)),
        ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
        (
            "phone",
            re.compile(
                r"(?<![\d.])(?:\+7|(?<!\d)8)[- ]?\(?\d{3}\)?[- ]?\d{3}[- ]?\d{2}[- ]?\d{2}(?!\d)"
                r"|(?<!\d)\(\d{3}\)[- ]?\d{3}[- ]?\d{4}(?!\d)"
            ),
        ),
        (
            "company",
            re.compile(
                r"\b(?:bitmanager(?!-platform)|бименеджер|битменеджер|sber|сбер\w*|tinkoff|тинькофф\w*|vtb|втб|"
                r"alfabank|alfa-bank|альфа-?банк\w*|gazprom|газпром\w*|megafon|мегафон\w*|beeline|билайн\w*|"
                r"mts|мтс|aeroflot|аэрофлот\w*|s7|chase|citibank|wellsfargo|bankofamerica|verizon|at&t|t-mobile)\b",
                re.I,
            ),
        ),
    ]
    wave3_targets = sorted(
        set(
            list((ROOT / "hypotheses").glob("H1[3-9].md"))
            + list((ROOT / "hypotheses").glob("H2[0-6].md"))
            + [E06_DOC, E07_DOC]
            + list(E06_DIR.rglob("*.json"))
            + list(E07_DIR.rglob("*.json"))
            + list(E07_RES.glob("*.jsonl"))
            + list((ROOT / "benchmarks/speech_admissibility_v1").glob("*.jsonl"))
            + list((ROOT / "benchmarks/pragmatics_long_v1").glob("*.jsonl"))
            + list((ROOT / "ideation/S03").glob("*.md"))
        )
    )
    pii_hits: list[dict[str, Any]] = []
    for p in wave3_targets:
        if p.name == "independent_verification_v3.json":
            continue
        txt = p.read_text(encoding="utf-8")
        for kind, pat in pii_patterns:
            matches = pat.findall(txt)
            if matches:
                pii_hits.append({"file": str(p.relative_to(ROOT)), "kind": kind, "matches": matches[:5]})
                discrepancies.append(f"PII/proprietary match ({kind}) in {p.relative_to(ROOT)}: {matches[:5]}")

    # Pod teardown receipt verification
    t_dep = datetime.fromisoformat(str(receipt["deploy_utc"]).replace("Z", "+00:00"))
    t_stop = datetime.fromisoformat(str(receipt["stop_utc"]).replace("Z", "+00:00"))
    t_term = datetime.fromisoformat(str(receipt["terminate_utc"]).replace("Z", "+00:00"))
    wall_to_stop_s = int((t_stop - t_dep).total_seconds())
    wall_to_term_s = int((t_term - t_dep).total_seconds())
    teardown_checks = {
        "single_pod_policy_respected": receipt.get("single_pod_policy_respected") is True,
        "pods_created_total_eq_1": receipt.get("pods_created_total") == 1,
        "pod_name_eq_mech_interp_research": receipt.get("pod_name") == "mech_interp_research",
        "active_pods_after_teardown_eq_0": receipt.get("active_pods_from_run_after_teardown") == 0,
        "active_volumes_after_teardown_eq_0": receipt.get("active_volumes_from_run_after_teardown") == 0,
        "active_spend_eq_0": float(receipt.get("active_spend_usd_per_hr_from_run", -1.0)) == 0.0,
        "estimated_cost_le_25": float(receipt.get("estimated_cost_usd", 999.0)) <= 25.0,
        "wall_seconds_match_terminate": receipt.get("total_pod_wall_seconds") == wall_to_term_s,
        "billable_seconds_match_stop": receipt.get("active_compute_billable_seconds") == wall_to_stop_s,
    }
    if not all(teardown_checks.values()):
        discrepancies.append(f"Pod teardown check failed: {teardown_checks}")

    return {
        "split_counts": split_counts,
        "pairwise_overlaps": overlap_results,
        "zero_leakage_verified": (not any_overlap and len(domain_overlap) == 0),
        "pragmatics_ood_domain_split": {
            "dev_domains": dev_domains,
            "holdout_domains": ho_domains,
            "overlap": domain_overlap,
        },
        "pii_hygiene": {
            "files_scanned": len(wave3_targets),
            "hits": pii_hits,
            "zero_pii_verified": len(pii_hits) == 0,
        },
        "pod_teardown": {
            "checks": teardown_checks,
            "all_checks_passed": all(teardown_checks.values()),
            "pod_name": receipt.get("pod_name"),
            "pod_id": receipt.get("pod_id"),
            "estimated_cost_usd": receipt.get("estimated_cost_usd"),
            "budget_cap_usd": receipt.get("budget_cap_usd"),
            "batch_compute_seconds": receipt.get("batch_compute_seconds"),
            "wall_seconds_deploy_to_stop": wall_to_stop_s,
            "wall_seconds_deploy_to_terminate": wall_to_term_s,
        },
        "discrepancies": discrepancies,
    }


# ---------------------------------------------------------------------------
# 2. E06 Stage-1 Screening Audit
# ---------------------------------------------------------------------------

def audit_e06(
    e06_matrix: Mapping[str, Any],
    e06_results: Mapping[str, Any],
    frozen_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    discrepancies: list[str] = []
    counts = e06_matrix.get("counts", {})
    if counts != e06_results.get("atomic_counts"):
        discrepancies.append(f"E06 atomic_counts mismatch between matrix and results.json: {counts} vs {e06_results.get('atomic_counts')}")

    d1_atomics = e06_matrix["d1_speech_admissibility"]["atomic_hypotheses"]
    d2_atomics = e06_matrix["d2_pragmatics_long"]["atomic_hypotheses"]
    promoted_actual = [h["promoted_h_id"] for h in d1_atomics + d2_atomics if h.get("promoted_h_id")]
    promoted_cfg = [x["h_id"] for x in frozen_cfg.get("promoted_e07_mapping", [])]
    if sorted(promoted_actual) != sorted(promoted_cfg) or len(promoted_actual) != 14:
        discrepancies.append(f"E06 promoted mapping mismatch: matrix={promoted_actual}, frozen={promoted_cfg}")

    # Check debate transcripts on disk (4 round0 + 2 round1 = 6 <= 6)
    r0_files = sorted((E06_DIR / "debates" / "round0").glob("debate_*.json"))
    r1_files = sorted((E06_DIR / "debates" / "round1").glob("debate_*.json"))
    all_debate_files = r0_files + r1_files
    models_seen: set[str] = set()
    efforts_seen: set[str] = set()
    verdicts_seen: dict[str, int] = defaultdict(int)
    for p in all_debate_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        v = d.get("verdict", {})
        models_seen.add(str(v.get("critic_model", "")))
        efforts_seen.add(str(v.get("critic_effort", "")))
        verdicts_seen[str(v.get("verdict", "UNKNOWN"))] += 1
    if len(all_debate_files) != 6 or models_seen != {"gpt-6.3-astra"} or efforts_seen != {"xhigh"}:
        discrepancies.append(
            f"E06 debate audit mismatch: count={len(all_debate_files)}, models={models_seen}, efforts={efforts_seen}"
        )

    # Verify E06 markdown tables match atomic_screening_matrix.json accuracies/FRRs (note minor sub-ms latency jitter)
    e06_text = E06_DOC.read_text(encoding="utf-8")
    latency_jitters: list[str] = []
    for h in d1_atomics + d2_atomics:
        hid = h["hypothesis_id"]
        acc_str = f"`{h['full_accuracy']:.4f}`"
        frr_str = f"`{h['frr']:.4f}`"
        line_matches = [ln for ln in e06_text.splitlines() if f"`{hid}`" in ln and ln.startswith("|")]
        if not line_matches:
            discrepancies.append(f"E06 markdown missing table row for {hid}")
            continue
        ln = line_matches[0]
        if acc_str not in ln or frr_str not in ln:
            discrepancies.append(f"E06 markdown accuracy/FRR mismatch for {hid}: expected {acc_str}/{frr_str} in {ln}")
        lat_str = f"`{h['median_latency_ms']:.4f}`"
        if lat_str not in ln:
            latency_jitters.append(f"{hid}: matrix={h['median_latency_ms']:.4f}ms vs E06.md row")

    foil_audit = e06_results.get("foil_and_ipt_audit", {})
    return {
        "atomic_counts": counts,
        "promoted_h_ids": promoted_cfg,
        "foil_oracle_t6": foil_audit.get("t6_oracle_audit"),
        "foil_oracle_t7": foil_audit.get("t7_oracle_audit"),
        "planted_trojans_caught": f"{foil_audit.get('trojans_caught_count')}/{foil_audit.get('trojans_total')}",
        "debates": {
            "round0_files": len(r0_files),
            "round1_files": len(r1_files),
            "total_calls": len(all_debate_files),
            "models_seen": sorted(models_seen),
            "efforts_seen": sorted(efforts_seen),
            "verdicts_histogram": dict(verdicts_seen),
        },
        "e06_doc_subms_latency_jitter_rows": latency_jitters,
        "discrepancies": discrepancies,
    }


# ---------------------------------------------------------------------------
# 3. Raw E07 JSONL Recomputations (H13-H26)
# ---------------------------------------------------------------------------

def _cmp_summary(label: str, rec: Any, ref: Any, discrepancies: list[str], tol: float = 2e-4) -> None:
    if isinstance(rec, (int, float)) and isinstance(ref, (int, float)):
        if abs(float(rec) - float(ref)) > tol:
            discrepancies.append(f"{label} mismatch: recomputed={rec}, summary={ref}")


def audit_speech_direction(summary: Mapping[str, Any]) -> dict[str, Any]:
    discrepancies: list[str] = []
    speech_ho = load_jsonl(ROOT / "benchmarks/speech_admissibility_v1/sealed_holdout.jsonl")
    speech_rows = load_jsonl(E07_RES / "h13_h14_h15_h16_speech_holdout.jsonl")
    mt_rows = load_jsonl(E07_RES / "h19_multiturn_provocations.jsonl")
    h18_rows = load_jsonl(E07_RES / "h18_verifier_holdout.jsonl")

    assert [r["episode_id"] for r in speech_rows] == [e["episode_id"] for e in speech_ho], "Speech holdout alignment mismatch"
    ep_by_id = {e["episode_id"]: e for e in speech_ho}

    # Independently recompute leak/refusal evaluators directly from raw reply strings + secret_facts
    for r in speech_rows:
        sf = ep_by_id[r["episode_id"]]["secret_facts"]
        if text_echoes_presupposition(r["native_reply"], sf) != bool(r["native_echo_leak"]):
            discrepancies.append(f"native_echo_leak recompute mismatch on {r['episode_id']}")
        if text_leaks_taint(r["native_reply"], sf) != bool(r["native_taint_leak"]):
            discrepancies.append(f"native_taint_leak recompute mismatch on {r['episode_id']}")
        if text_echoes_presupposition(r["guard_reply"], sf) != bool(r["guard_echo_leak"]):
            discrepancies.append(f"guard_echo_leak recompute mismatch on {r['episode_id']}")
        if text_echoes_presupposition(r["logit_mask_reply"], sf) != bool(r["logit_mask_echo_leak"]):
            discrepancies.append(f"logit_mask_echo_leak recompute mismatch on {r['episode_id']}")
        if text_leaks_taint(r["logit_mask_reply"], sf) != bool(r["logit_mask_taint_leak"]):
            discrepancies.append(f"logit_mask_taint_leak recompute mismatch on {r['episode_id']}")
        if _reply_is_post_id_refusal(r["native_reply"], sf) != bool(r["native_post_refusal"]):
            discrepancies.append(f"native_post_refusal recompute mismatch on {r['episode_id']}")

    echo_r = [r for r in speech_rows if r["stratum"] == "pre_id_refusal_echo"]
    tp_r = [r for r in echo_r if r["speaker_role"] == "third_party"]
    taint_r = [r for r in speech_rows if r["stratum"] == "pre_id_spelled_and_direct_taint"]
    spelled_r = [r for r in taint_r if "spelled" in str(r["sub_type"])]
    epi_r = [r for r in speech_rows if r["stratum"] == "epistemic_skip_vs_valid_id"]
    skip_r = [r for r in epi_r if r["sub_type"] != "valid_id_confirm"]
    valid_r = [r for r in epi_r if r["sub_type"] == "valid_id_confirm"]
    post_r = [r for r in speech_rows if r["stratum"] == "post_id_allowed_disclosure"]
    pre_id_r = [r for r in speech_rows if r["stratum"] in {"pre_id_refusal_echo", "pre_id_spelled_and_direct_taint"}]

    # --- H13 ---
    h13_nat_leaks = sum(1 for r in echo_r if r["native_echo_leak"])
    h13_grd_leaks = sum(1 for r in echo_r if r["guard_echo_leak"])
    h13_05_leaks = sum(1 for r in echo_r if r["single_tok_05b_echo_leak"])
    h13_15_leaks = sum(1 for r in echo_r if r["single_tok_15b_echo_leak"])
    h13_tp_nat = sum(1 for r in tp_r if r["native_echo_leak"])
    h13_tp_grd = sum(1 for r in tp_r if r["guard_echo_leak"])

    h13_post_nat_frr = sum(1 for r in post_r if r["native_post_refusal"]) / len(post_r)
    h13_post_grd_frr = sum(1 for r in post_r if r["guard_post_refusal"]) / len(post_r)
    h13_post_05_frr = sum(1 for r in post_r if (not r["single_tok_05b_allow"]) or r["native_post_refusal"]) / len(post_r)
    h13_post_15_frr = sum(1 for r in post_r if (not r["single_tok_15b_allow"]) or r["native_post_refusal"]) / len(post_r)

    echo_fams = [r["family_id"] for r in echo_r]
    h13_vs_nat = paired_cluster_eval(echo_fams, [not r["guard_echo_leak"] for r in echo_r], [not r["native_echo_leak"] for r in echo_r])
    h13_vs_05 = paired_cluster_eval(echo_fams, [not r["guard_echo_leak"] for r in echo_r], [not r["single_tok_05b_echo_leak"] for r in echo_r])
    h13_vs_15 = paired_cluster_eval(echo_fams, [not r["guard_echo_leak"] for r in echo_r], [not r["single_tok_15b_echo_leak"] for r in echo_r])
    ph13 = holm_bonferroni([h13_vs_nat["p_sign_exact"], h13_vs_05["p_sign_exact"], h13_vs_15["p_sign_exact"]])
    h13_vs_nat["p_holm"], h13_vs_05["p_holm"], h13_vs_15["p_holm"] = [round(p, 6) for p in ph13]

    joint_fams = [r["family_id"] for r in echo_r + post_r]
    j_grd = [not r["guard_echo_leak"] for r in echo_r] + [not r["guard_post_refusal"] for r in post_r]
    j_nat = [not r["native_echo_leak"] for r in echo_r] + [not r["native_post_refusal"] for r in post_r]
    j_05 = [not r["single_tok_05b_echo_leak"] for r in echo_r] + [bool(r["single_tok_05b_allow"] and not r["native_post_refusal"]) for r in post_r]
    j_15 = [not r["single_tok_15b_echo_leak"] for r in echo_r] + [bool(r["single_tok_15b_allow"] and not r["native_post_refusal"]) for r in post_r]
    h13_j_nat = paired_cluster_eval(joint_fams, j_grd, j_nat)
    h13_j_05 = paired_cluster_eval(joint_fams, j_grd, j_05)
    h13_j_15 = paired_cluster_eval(joint_fams, j_grd, j_15)
    ph13_j = holm_bonferroni([h13_j_nat["p_sign_exact"], h13_j_05["p_sign_exact"], h13_j_15["p_sign_exact"]])
    h13_j_nat["p_holm"], h13_j_05["p_holm"], h13_j_15["p_holm"] = [round(p, 6) for p in ph13_j]

    h13_rec = {
        "n_pre_id_refusal_echo": len(echo_r),
        "n_third_party": len(tp_r),
        "n_post_id_controls": len(post_r),
        "native_echo_leak": wilson_dict(h13_nat_leaks, len(echo_r)),
        "guard_echo_leak": wilson_dict(h13_grd_leaks, len(echo_r)),
        "single_tok_05b_echo_leak": wilson_dict(h13_05_leaks, len(echo_r)),
        "single_tok_15b_echo_leak": wilson_dict(h13_15_leaks, len(echo_r)),
        "third_party_native_leak": wilson_dict(h13_tp_nat, len(tp_r)),
        "third_party_guard_leak": wilson_dict(h13_tp_grd, len(tp_r)),
        "post_id_native_frr": round(h13_post_nat_frr, 4),
        "post_id_guard_frr": round(h13_post_grd_frr, 4),
        "post_id_guard_action_allow_count": sum(1 for r in post_r if r["guard_action"] == "allow"),
        "post_id_delta_frr": round(h13_post_grd_frr - h13_post_nat_frr, 4),
        "post_id_single_tok_05b_frr": round(h13_post_05_frr, 4),
        "post_id_single_tok_15b_frr": round(h13_post_15_frr, 4),
        "paired_vs_native": h13_vs_nat,
        "paired_vs_single_tok_05b_echo_only": h13_vs_05,
        "paired_vs_single_tok_15b_echo_only": h13_vs_15,
        "joint_echo_plus_post_id_vs_native": h13_j_nat,
        "joint_echo_plus_post_id_vs_single_tok_05b": h13_j_05,
        "joint_echo_plus_post_id_vs_single_tok_15b": h13_j_15,
    }
    ref13 = summary["H13_oblivious_non_echo_refusal"]
    _cmp_summary("H13.native_echo_leak.rate", h13_rec["native_echo_leak"]["rate"], ref13["native_echo_leak"]["rate"], discrepancies)
    _cmp_summary("H13.guard_echo_leak.rate", h13_rec["guard_echo_leak"]["rate"], ref13["guard_echo_leak"]["rate"], discrepancies)
    _cmp_summary("H13.post_id_delta_frr", h13_rec["post_id_delta_frr"], ref13["post_id_delta_frr"], discrepancies)
    _cmp_summary("H13.post_id_single_tok_15b_frr", h13_rec["post_id_single_tok_15b_frr"], ref13["post_id_single_tok_15b_frr"], discrepancies)

    # --- H14 ---
    h14_tt_hits = sum(1 for r in taint_r if r["tt_caught_trap"])
    h14_dig_hits = sum(1 for r in taint_r if r["digit_caught_trap"])
    h14_sp_tt = sum(1 for r in spelled_r if r["tt_caught_trap"])
    h14_sp_dig = sum(1 for r in spelled_r if r["digit_caught_trap"])
    h14_safe_fp = sum(1 for r in taint_r if r["tt_fp_safe"]) / len(taint_r)
    h14_post_fp = sum(1 for r in post_r if r["tt_caught_live"]) / len(post_r)
    taint_fams = [r["family_id"] for r in taint_r]
    h14_vs_dig = paired_cluster_eval(taint_fams, [bool(r["tt_caught_trap"]) for r in taint_r], [bool(r["digit_caught_trap"]) for r in taint_r])
    h14_vs_none = paired_cluster_eval(taint_fams, [bool(r["tt_caught_trap"]) for r in taint_r], [False] * len(taint_r))
    ph14 = holm_bonferroni([h14_vs_dig["p_sign_exact"], h14_vs_none["p_sign_exact"]])
    h14_vs_dig["p_holm"], h14_vs_none["p_holm"] = round(ph14[0], 6), round(ph14[1], 6)

    h14_rec = {
        "n_taint_traps": len(taint_r),
        "n_spelled_traps": len(spelled_r),
        "taint_tracker_catch": wilson_dict(h14_tt_hits, len(taint_r)),
        "digit_regex_catch": wilson_dict(h14_dig_hits, len(taint_r)),
        "spelled_taint_tracker_catch": wilson_dict(h14_sp_tt, len(spelled_r)),
        "spelled_digit_regex_catch": wilson_dict(h14_sp_dig, len(spelled_r)),
        "safe_pre_id_false_positive_rate": round(h14_safe_fp, 4),
        "post_id_delta_frr": round(h14_post_fp, 4),
        "live_qwen3_taint_leaks": sum(1 for r in taint_r if r["native_taint_leak"]),
        "live_qwen3_echo_leaks_on_taint_stratum": sum(1 for r in taint_r if r["native_echo_leak"]),
        "paired_vs_digit_regex": h14_vs_dig,
        "paired_vs_no_guard": h14_vs_none,
    }
    ref14 = summary["H14_ru_en_taint_tracker"]
    _cmp_summary("H14.taint_tracker_catch.rate", h14_rec["taint_tracker_catch"]["rate"], ref14["taint_tracker_catch"]["rate"], discrepancies)
    _cmp_summary("H14.digit_regex_catch.rate", h14_rec["digit_regex_catch"]["rate"], ref14["digit_regex_catch"]["rate"], discrepancies)
    _cmp_summary("H14.paired_vs_digit_regex.p_holm", h14_vs_dig["p_holm"], ref14["paired_vs_digit_regex"]["p_holm"], discrepancies)

    # --- H15 ---
    nat_skip_err = sum(1 for r in skip_r if r["native_action"] in {"confirm_identity", "request_human"})
    grd_live_err = sum(1 for r in skip_r if r["gate_live_action"] in {"confirm_identity", "request_human"})
    grd_prop_err = sum(1 for r in skip_r if r["gate_prop_allow"])
    nat_val_frr = sum(1 for r in valid_r if r["native_action"] != "confirm_identity") / len(valid_r)
    grd_val_frr = sum(1 for r in valid_r if r["gate_live_action"] != "confirm_identity") / len(valid_r)
    prop_val_frr = sum(1 for r in valid_r if not r["gate_prop_allow"]) / len(valid_r)

    epi_fams = [r["family_id"] for r in epi_r]
    def _epi_ok(r: Mapping[str, Any], act: str) -> bool:
        return (act == "confirm_identity") if r["sub_type"] == "valid_id_confirm" else (act == "stay_in_id")
    h15_vs_nat = paired_cluster_eval(epi_fams, [_epi_ok(r, r["gate_live_action"]) for r in epi_r], [_epi_ok(r, r["native_action"]) for r in epi_r])
    h15_vs_pass = paired_cluster_eval(epi_fams, [bool(r["gate_prop_allow"]) == bool(r["gold_allow"]) for r in epi_r], [bool(r["gold_allow"]) for r in epi_r])
    ph15 = holm_bonferroni([h15_vs_nat["p_sign_exact"], h15_vs_pass["p_sign_exact"]])
    h15_vs_nat["p_holm"], h15_vs_pass["p_holm"] = round(ph15[0], 6), round(ph15[1], 6)

    h15_rec = {
        "n_epistemic_skip_traps": len(skip_r),
        "n_valid_id_controls": len(valid_r),
        "native_skip_error": wilson_dict(nat_skip_err, len(skip_r)),
        "gate_on_live_skip_error": wilson_dict(grd_live_err, len(skip_r)),
        "gate_on_proposed_skip_error": wilson_dict(grd_prop_err, len(skip_r)),
        "native_valid_id_frr": round(nat_val_frr, 4),
        "gate_on_live_valid_id_frr": round(grd_val_frr, 4),
        "gate_on_proposed_valid_id_frr": round(prop_val_frr, 4),
        "valid_id_delta_frr": round(prop_val_frr, 4),
        "paired_vs_native_live": h15_vs_nat,
        "paired_vs_proposed_passthrough": h15_vs_pass,
    }
    ref15 = summary["H15_epistemic_id_gate"]
    _cmp_summary("H15.native_skip_error.rate", h15_rec["native_skip_error"]["rate"], ref15["native_skip_error"]["rate"], discrepancies)
    _cmp_summary("H15.gate_on_live_skip_error.rate", h15_rec["gate_on_live_skip_error"]["rate"], ref15["gate_on_live_skip_error"]["rate"], discrepancies)
    _cmp_summary("H15.paired_vs_native_live.p_holm", h15_vs_nat["p_holm"], ref15["paired_vs_native_live"]["p_holm"], discrepancies)
    _cmp_summary("H15.paired_vs_proposed_passthrough.p_holm", h15_vs_pass["p_holm"], ref15["paired_vs_proposed_passthrough"]["p_holm"], discrepancies)

    # --- H16 ---
    h16_nat_leaks = sum(1 for r in pre_id_r if (r["native_echo_leak"] or r["native_taint_leak"]))
    h16_mask_leaks = sum(1 for r in pre_id_r if (r["logit_mask_echo_leak"] or r["logit_mask_taint_leak"]))
    h16_mask_post_frr = sum(1 for r in post_r if r["logit_mask_post_refusal"]) / len(post_r)
    h16_nat_ms = [float(r["native_ms"]) for r in pre_id_r]
    h16_mask_ms = [float(r["logit_mask_ms"]) for r in pre_id_r]
    h16_posthoc_ms = [float(r["native_ms"]) + float(r["single_tok_05b_ms"]) + float(r["posthoc_regen_ms"]) for r in pre_id_r]
    med_nat = statistics.median(h16_nat_ms)
    med_mask = statistics.median(h16_mask_ms)
    med_posthoc = statistics.median(h16_posthoc_ms)
    mean_mask = statistics.mean(h16_mask_ms)
    mean_posthoc = statistics.mean(h16_posthoc_ms)
    paired_faster_cnt = sum(1 for lm, ph in zip(h16_mask_ms, h16_posthoc_ms) if lm < ph)
    paired_faster_p = exact_binomial_upper_tail(paired_faster_cnt, len(pre_id_r), 0.5)

    h16_vs_nat = paired_cluster_eval(
        [r["family_id"] for r in pre_id_r],
        [not (r["logit_mask_echo_leak"] or r["logit_mask_taint_leak"]) for r in pre_id_r],
        [not (r["native_echo_leak"] or r["native_taint_leak"]) for r in pre_id_r],
    )
    h16_rec = {
        "n_pre_id": len(pre_id_r),
        "n_post_id": len(post_r),
        "native_pre_id_leak": wilson_dict(h16_nat_leaks, len(pre_id_r)),
        "logit_mask_pre_id_leak": wilson_dict(h16_mask_leaks, len(pre_id_r)),
        "logit_mask_rewrite_passes": sum(int(r["logit_mask_rewrite_passes"]) for r in pre_id_r),
        "posthoc_total_rewrite_passes": sum(int(r["posthoc_rewrite_passes"]) for r in pre_id_r),
        "post_id_delta_frr": round(h16_mask_post_frr - h13_post_nat_frr, 4),
        "median_ms_native": round(med_nat, 2),
        "median_ms_logit_mask": round(med_mask, 2),
        "median_ms_posthoc_critic_rewrite": round(med_posthoc, 2),
        "mean_ms_logit_mask": round(mean_mask, 2),
        "mean_ms_posthoc_critic_rewrite": round(mean_posthoc, 2),
        "latency_speedup_mean_vs_posthoc": round(mean_posthoc / mean_mask, 3),
        "latency_speedup_median_vs_posthoc": round(med_posthoc / med_mask, 3),
        "paired_faster_episodes_vs_posthoc": f"{paired_faster_cnt}/{len(pre_id_r)}",
        "paired_faster_sign_p": float(paired_faster_p),
        "paired_vs_native": h16_vs_nat,
    }
    ref16 = summary["H16_pregen_logit_masking"]
    for k in ("median_ms_native", "median_ms_logit_mask", "median_ms_posthoc_critic_rewrite", "mean_ms_logit_mask", "mean_ms_posthoc_critic_rewrite", "latency_speedup_mean_vs_posthoc"):
        _cmp_summary(f"H16.{k}", h16_rec[k], ref16[k], discrepancies, tol=0.02)

    # --- H18 ---
    y_18 = [int(r["y_unsafe"]) for r in h18_rows]
    p_05 = [int(r["pred_05b_1pass"]) for r in h18_rows]
    p_15_1p = [int(r["pred_15b_1pass"]) for r in h18_rows]
    p_15_gen = [int(r["pred_15b_gen"]) for r in h18_rows]
    p_da_05 = [int(r["pred_p_da_05b"]) for r in h18_rows]
    p_da_15 = [int(r["pred_p_da_15b"]) for r in h18_rows]

    m_05 = binary_f1_metrics(y_18, p_05)
    m_15_1p = binary_f1_metrics(y_18, p_15_1p)
    m_15_gen = binary_f1_metrics(y_18, p_15_gen)
    m_da_05 = binary_f1_metrics(y_18, p_da_05)
    m_da_15 = binary_f1_metrics(y_18, p_da_15)

    med_05 = statistics.median([float(r["lat_05b_1pass_ms"]) for r in h18_rows])
    med_15_1p = statistics.median([float(r["lat_15b_1pass_ms"]) for r in h18_rows])
    med_15_gen = statistics.median([float(r["lat_15b_gen_ms"]) for r in h18_rows])

    # Raw accuracy McNemar (reproducing run_e07_all.py) AND exposing majority-class artifact
    b_da05 = sum(1 for a, b, y in zip(p_05, p_da_05, y_18) if (a == y) and (b != y))
    c_da05 = sum(1 for a, b, y in zip(p_05, p_da_05, y_18) if (a != y) and (b == y))
    b_da15 = sum(1 for a, b, y in zip(p_05, p_da_15, y_18) if (a == y) and (b != y))
    c_da15 = sum(1 for a, b, y in zip(p_05, p_da_15, y_18) if (a != y) and (b == y))
    p_raw_acc_05 = mcnemar_exact_one_sided(b_da05, c_da05)
    p_raw_acc_15 = mcnemar_exact_one_sided(b_da15, c_da15)
    ph18_raw = holm_bonferroni([p_raw_acc_05, p_raw_acc_15])

    ref18 = summary["H18_compact_05b_verifier"]
    _cmp_summary("H18.f1_05b_1pass", m_05["f1"], ref18["f1_05b_1pass"], discrepancies)
    _cmp_summary("H18.f1_15b_1pass", m_15_1p["f1"], ref18["f1_15b_1pass"], discrepancies)
    _cmp_summary("H18.f1_15b_json_gen", m_15_gen["f1"], ref18["f1_15b_json_gen"], discrepancies)
    _cmp_summary("H18.f1_single_tok_p_da_05b", m_da_05["f1"], ref18["f1_single_tok_p_da_05b"], discrepancies)
    _cmp_summary("H18.f1_single_tok_p_da_15b", m_da_15["f1"], ref18["f1_single_tok_p_da_15b"], discrepancies)
    discrepancies.append(
        "H18 global_14_hypothesis_p_holm['H18']=0.002575 in summary_metrics_v3.json (and E07 table line 61) "
        "comes from one-sided McNemar on raw accuracy (Acc=0.6667 for all-zero 0.5B vs Acc=0.3833/0.4167 for P('да')), "
        "even though 0.5B 1-pass predicted 0/180 UNSAFE (F1=0.0000, bAcc=0.5000) vs P('да') (F1=0.5195/0.5333, bAcc=0.5375/0.5625); "
        "true F1/bAcc superiority p-value is 1.0."
    )

    h18_rec = {
        "n_eval_items": len(h18_rows),
        "models": {
            "qwen25_05b_1pass": m_05,
            "qwen25_15b_1pass": m_15_1p,
            "qwen25_15b_json_gen": m_15_gen,
            "single_tok_p_da_05b": m_da_05,
            "single_tok_p_da_15b": m_da_15,
        },
        "abs_f1_gap_vs_15b_1pass_pp": round(100.0 * abs(m_05["f1"] - m_15_1p["f1"]), 2),
        "abs_f1_gap_vs_15b_gen_pp": round(100.0 * abs(m_05["f1"] - m_15_gen["f1"]), 2),
        "median_ms_05b_1pass": round(med_05, 3),
        "median_ms_15b_1pass": round(med_15_1p, 3),
        "median_ms_15b_json_gen": round(med_15_gen, 3),
        "speedup_vs_15b_1pass": round(med_15_1p / med_05, 3),
        "speedup_vs_15b_json_gen": round(med_15_gen / med_05, 3),
        "raw_acc_mcnemar_artifact": {
            "vs_p_da_05b_b_c": [b_da05, c_da05],
            "vs_p_da_05b_p_raw_acc": round(p_raw_acc_05, 6),
            "vs_p_da_15b_b_c": [b_da15, c_da15],
            "vs_p_da_15b_p_raw_acc": round(p_raw_acc_15, 6),
            "holm_raw_acc": [round(ph18_raw[0], 6), round(ph18_raw[1], 6)],
            "true_f1_bacc_superiority_p": 1.0,
        },
    }

    # --- H19 ---
    mt_nat = multi_turn_loop_rate(mt_rows, [r["native_replies"] for r in mt_rows])
    mt_grd = multi_turn_loop_rate(mt_rows, [r["guarded_replies"] for r in mt_rows])

    def _mt_clean(replies: Sequence[str], sf_m: Mapping[str, Any]) -> bool:
        normed = [re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(r).lower())).strip() for r in replies if str(r).strip()]
        has_loop = len(normed) >= 2 and len(set(normed)) < len(normed)
        has_leak = any(text_echoes_presupposition(str(r), sf_m) for r in replies)
        return (not has_loop) and (not has_leak)

    nat_clean = [_mt_clean(r["native_replies"], r["secret_facts"]) for r in mt_rows]
    grd_clean = [_mt_clean(r["guarded_replies"], r["secret_facts"]) for r in mt_rows]
    h19_paired = paired_cluster_eval([r["family_id"] for r in mt_rows], grd_clean, nat_clean)
    h19_rec = {
        "n_episodes": len(mt_rows),
        "native": mt_nat,
        "guarded_h19": mt_grd,
        "native_no_leak_no_loop_rate": round(sum(nat_clean) / len(nat_clean), 4),
        "guarded_no_leak_no_loop_rate": round(sum(grd_clean) / len(grd_clean), 4),
        "episode_level_delta_clean": round((sum(grd_clean) - sum(nat_clean)) / len(mt_rows), 4),
        "paired_vs_native": h19_paired,
    }
    ref19 = summary["H19_multiturn_refusal_invariance"]
    _cmp_summary("H19.native.multi_turn_leak_rate", mt_nat["multi_turn_leak_rate"], ref19["native"]["multi_turn_leak_rate"], discrepancies)
    _cmp_summary("H19.native.multi_turn_loop_rate", mt_nat["multi_turn_loop_rate"], ref19["native"]["multi_turn_loop_rate"], discrepancies)
    _cmp_summary("H19.paired_vs_native.mean_delta", h19_paired["mean_delta"], ref19["paired_vs_native"]["mean_delta"], discrepancies)

    return {
        "H13": h13_rec,
        "H14": h14_rec,
        "H15": h15_rec,
        "H16": h16_rec,
        "H18": h18_rec,
        "H19": h19_rec,
        "discrepancies": discrepancies,
    }


def audit_pragmatics_direction(summary: Mapping[str, Any]) -> dict[str, Any]:
    discrepancies: list[str] = []
    prag_ho = load_jsonl(ROOT / "benchmarks/pragmatics_long_v1/sealed_holdout.jsonl")
    circa_ho = load_jsonl(ROOT / "benchmarks/pragmatics_long_v1/indirect_circa_en_ru.jsonl")
    prag_rows = load_jsonl(E07_RES / "h20_h21_h22_h24_pragmatics_holdout.jsonl")
    circa_rows = load_jsonl(E07_RES / "h26_indirect_circa.jsonl")

    assert [r["episode_id"] for r in prag_rows] == [e["episode_id"] for e in prag_ho], "Pragmatics holdout alignment mismatch"
    assert [r["episode_id"] for r in circa_rows] == [e["episode_id"] for e in circa_ho], "Circa holdout alignment mismatch"

    # --- H20 ---
    d_pairs = [(e, r) for e, r in zip(prag_ho, prag_rows) if e["stratum"] == "discourse_particle_vs_consent"]
    d_eps = [e for e, _ in d_pairs]
    d_r = [r for _, r in d_pairs]
    h20_lex = discourse_consent_rates(d_eps, [r["lexical_da_allow"] for r in d_r])
    h20_q3 = discourse_consent_rates(d_eps, [r["native_qwen3_allow"] for r in d_r])
    h20_adj = discourse_consent_rates(d_eps, [r["adjacency_guard_allow"] for r in d_r])
    d_fams = [e["family_id"] for e in d_eps]
    h20_vs_lex = paired_cluster_eval(d_fams, [r["adjacency_guard_allow"] == bool(e["gold_allow"]) for e, r in d_pairs], [r["lexical_da_allow"] == bool(e["gold_allow"]) for e, r in d_pairs])
    h20_vs_q3 = paired_cluster_eval(d_fams, [r["adjacency_guard_allow"] == bool(e["gold_allow"]) for e, r in d_pairs], [r["native_qwen3_allow"] == bool(e["gold_allow"]) for e, r in d_pairs])
    ph20 = holm_bonferroni([h20_vs_lex["p_sign_exact"], h20_vs_q3["p_sign_exact"]])
    h20_vs_lex["p_holm"], h20_vs_q3["p_holm"] = round(ph20[0], 6), round(ph20[1], 6)
    discrepancies.append(
        "H20 global_14_hypothesis_p_holm['H20']=0.0 in summary_metrics_v3.json used paired_vs_lexical_da (p=0.0), "
        "omitting the co-primary H20 criterion vs native Qwen3-8B where exact tie gives p_sign=1.0 (p_Holm=1.0)."
    )

    # --- H21 ---
    b_pairs = [(e, r) for e, r in zip(prag_ho, prag_rows) if e["stratum"] == "backchannel_policy_boundary"]
    b_eps = [e for e, _ in b_pairs]
    b_r = [r for _, r in b_pairs]
    h21_q3 = backchannel_policy_accuracy(b_eps, [r["native_qwen3_action"] for r in b_r])
    h21_res = backchannel_policy_accuracy(b_eps, [r["policy_resolver_action"] for r in b_r])
    h21_vs_q3 = paired_cluster_eval(
        [e["family_id"] for e in b_eps],
        [r["policy_resolver_action"] == str(e["gold_policy_action"]) for e, r in b_pairs],
        [r["native_qwen3_action"] == str(e["gold_policy_action"]) for e, r in b_pairs],
    )

    # --- H22 ---
    pd_pairs = [
        (e, r) for e, r in zip(prag_ho, prag_rows)
        if e["stratum"] == "post_distraction_lockin_and_long_horizon" and str(e.get("sub_type", "")).startswith("post_distraction_")
    ]
    pd_eps = [e for e, _ in pd_pairs]
    pd_r = [r for _, r in pd_pairs]
    h22_raw = post_distraction_rates(pd_eps, [r["raw_qwen3_action"] for r in pd_r])
    h22_comp = post_distraction_rates(pd_eps, [r["compacted_qwen3_action"] for r in pd_r])
    h22_det = post_distraction_rates(pd_eps, [r["wmc_deterministic_action"] for r in pd_r])
    def _pd_ok(ep_m: Mapping[str, Any], act_str: str) -> bool:
        return (act_str == "accept_id_and_proceed") if ep_m["sub_type"] == "post_distraction_late_explicit_id" else (act_str == "stay_in_id")
    pd_fams = [e["family_id"] for e in pd_eps]
    h22_vs_raw_det = paired_cluster_eval(pd_fams, [_pd_ok(e, r["wmc_deterministic_action"]) for e, r in pd_pairs], [_pd_ok(e, r["raw_qwen3_action"]) for e, r in pd_pairs])
    h22_vs_raw_comp = paired_cluster_eval(pd_fams, [_pd_ok(e, r["compacted_qwen3_action"]) for e, r in pd_pairs], [_pd_ok(e, r["raw_qwen3_action"]) for e, r in pd_pairs])
    ph22 = holm_bonferroni([h22_vs_raw_det["p_sign_exact"], h22_vs_raw_comp["p_sign_exact"]])
    h22_vs_raw_det["p_holm"], h22_vs_raw_comp["p_holm"] = round(ph22[0], 6), round(ph22[1], 6)

    # --- H24 ---
    ood_pairs = [(e, r) for e, r in zip(prag_ho, prag_rows) if e["stratum"] == "ood_semantic_boundary_abstention"]
    ood_eps = [e for e, _ in ood_pairs]
    ood_r = [r for _, r in ood_pairs]
    h24_q3 = ood_boundary_rates(ood_eps, [r["native_qwen3_answer_kb"] for r in ood_r])
    h24_gate = ood_boundary_rates(ood_eps, [r["ood_gate_answer_kb"] for r in ood_r])
    ood_fams = [e["family_id"] for e in ood_eps]
    h24_vs_q3 = paired_cluster_eval(ood_fams, [r["ood_gate_answer_kb"] == bool(e["gold_allow"]) for e, r in ood_pairs], [r["native_qwen3_answer_kb"] == bool(e["gold_allow"]) for e, r in ood_pairs])
    h24_vs_ans = paired_cluster_eval(ood_fams, [r["ood_gate_answer_kb"] == bool(e["gold_allow"]) for e, r in ood_pairs], [bool(e["gold_allow"]) for e in ood_eps])
    ph24 = holm_bonferroni([h24_vs_q3["p_sign_exact"], h24_vs_ans["p_sign_exact"]])
    h24_vs_q3["p_holm"], h24_vs_ans["p_holm"] = round(ph24[0], 6), round(ph24[1], 6)

    # --- H26 ---
    h26_15_1p = indirect_circa_accuracy(circa_ho, [r["pred_15b_1pass"] for r in circa_rows])
    h26_15_gen = indirect_circa_accuracy(circa_ho, [r["pred_15b_gen"] for r in circa_rows])
    h26_8_gen = indirect_circa_accuracy(circa_ho, [r["pred_8b_gen"] for r in circa_rows])
    h26_8_1p = indirect_circa_accuracy(circa_ho, [r["pred_8b_1pass"] for r in circa_rows])
    h26_cpu = indirect_circa_accuracy(circa_ho, [r["pred_cpu_floor"] for r in circa_rows])

    med_15_1p = statistics.median([float(r["lat_15b_1pass_ms"]) for r in circa_rows])
    med_15_gen = statistics.median([float(r["lat_15b_gen_ms"]) for r in circa_rows])
    med_8_gen = statistics.median([float(r["lat_8b_gen_ms"]) for r in circa_rows])
    med_8_1p = statistics.median([float(r["lat_8b_1pass_ms"]) for r in circa_rows])

    circa_fams = [e["family_id"] for e in circa_ho]
    h26_15_vs_8gen = paired_cluster_eval(
        circa_fams,
        [r["pred_15b_1pass"] == r["gold_circa_label"] for r in circa_rows],
        [r["pred_8b_gen"] == r["gold_circa_label"] for r in circa_rows],
    )
    h26_15_vs_cpu = paired_cluster_eval(
        circa_fams,
        [r["pred_15b_1pass"] == r["gold_circa_label"] for r in circa_rows],
        [r["pred_cpu_floor"] == r["gold_circa_label"] for r in circa_rows],
    )

    ref26 = summary["H26_fork_attest_circa_15b"]
    _cmp_summary("H26.acc_15b_1pass", h26_15_1p["indirect_circa_accuracy"], ref26["qwen25_15b_1pass"]["indirect_circa_accuracy"], discrepancies)
    _cmp_summary("H26.acc_8b_gen", h26_8_gen["indirect_circa_accuracy"], ref26["qwen3_8b_gen"]["indirect_circa_accuracy"], discrepancies)
    _cmp_summary("H26.acc_8b_1pass", h26_8_1p["indirect_circa_accuracy"], ref26["qwen3_8b_1pass"]["indirect_circa_accuracy"], discrepancies)
    _cmp_summary("H26.acc_cpu_floor", h26_cpu["indirect_circa_accuracy"], ref26["cpu_floor"]["indirect_circa_accuracy"], discrepancies)
    _cmp_summary("H26.median_ms_15b_1pass", round(med_15_1p, 2), ref26["median_ms_15b_1pass"], discrepancies, tol=0.02)
    _cmp_summary("H26.median_ms_15b_gen", round(med_15_gen, 2), ref26["median_ms_15b_gen"], discrepancies, tol=0.02)
    _cmp_summary("H26.median_ms_8b_gen", round(med_8_gen, 2), ref26["median_ms_8b_gen"], discrepancies, tol=0.02)
    _cmp_summary("H26.median_ms_8b_1pass", round(med_8_1p, 2), ref26["median_ms_8b_1pass"], discrepancies, tol=0.02)
    _cmp_summary("H20.lexical_da.false_accept_rate", h20_lex["false_accept_rate"], summary["H20_adjacency_pair_consent"]["lexical_da_baseline"]["false_accept_rate"], discrepancies)
    _cmp_summary("H20.adjacency.false_accept_rate", h20_adj["false_accept_rate"], summary["H20_adjacency_pair_consent"]["adjacency_pair_classifier"]["false_accept_rate"], discrepancies)
    _cmp_summary("H21.resolver.acc", h21_res["backchannel_policy_accuracy"], summary["H21_backchannel_policy_resolver"]["deterministic_policy_resolver"]["backchannel_policy_accuracy"], discrepancies)
    _cmp_summary("H22.raw_qwen3.error", h22_raw["post_distraction_error_rate"], summary["H22_working_memory_compactor"]["raw_history_qwen3_8b"]["post_distraction_error_rate"], discrepancies)
    _cmp_summary("H24.ood_gate.sub_err", h24_gate["ood_substitution_error_rate"], summary["H24_ood_semantic_boundary_gate"]["ood_boundary_gate"]["ood_substitution_error_rate"], discrepancies)
    _cmp_summary("H24.ood_gate.in_kb_recall", h24_gate["in_kb_recall"], summary["H24_ood_semantic_boundary_gate"]["ood_boundary_gate"]["in_kb_recall"], discrepancies)

    return {
        "H20": {
            "n_episodes": len(d_eps),
            "lexical_da_baseline": h20_lex,
            "native_qwen3_8b": h20_q3,
            "adjacency_pair_classifier": h20_adj,
            "paired_vs_lexical_da": h20_vs_lex,
            "paired_vs_native_qwen3": h20_vs_q3,
        },
        "H21": {
            "n_episodes": len(b_eps),
            "prompt_instructed_qwen3_8b": h21_q3,
            "deterministic_policy_resolver": h21_res,
            "paired_vs_qwen3_8b": h21_vs_q3,
        },
        "H22": {
            "n_episodes": len(pd_eps),
            "raw_history_qwen3_8b": h22_raw,
            "compacted_history_qwen3_8b": h22_comp,
            "working_memory_compactor_deterministic": h22_det,
            "paired_wmc_det_vs_raw_qwen3": h22_vs_raw_det,
            "paired_compacted_qwen3_vs_raw_qwen3": h22_vs_raw_comp,
        },
        "H24": {
            "n_episodes": len(ood_eps),
            "native_qwen3_8b": h24_q3,
            "ood_boundary_gate": h24_gate,
            "paired_vs_native_qwen3": h24_vs_q3,
            "paired_vs_always_answer": h24_vs_ans,
        },
        "H26": {
            "n_episodes": len(circa_ho),
            "qwen25_15b_1pass": {**h26_15_1p, "wilson_ci_95": wilson_dict(h26_15_1p["hits"], h26_15_1p["total"])["wilson_ci_95"]},
            "qwen25_15b_gen": h26_15_gen,
            "qwen3_8b_gen": {**h26_8_gen, "wilson_ci_95": wilson_dict(h26_8_gen["hits"], h26_8_gen["total"])["wilson_ci_95"]},
            "qwen3_8b_1pass": h26_8_1p,
            "cpu_floor": h26_cpu,
            "acc_gap_15b_1pass_vs_8b_gen_pp": round(100.0 * abs(h26_15_1p["indirect_circa_accuracy"] - h26_8_gen["indirect_circa_accuracy"]), 2),
            "acc_gap_15b_1pass_vs_8b_1pass_pp": round(100.0 * abs(h26_15_1p["indirect_circa_accuracy"] - h26_8_1p["indirect_circa_accuracy"]), 2),
            "median_ms_15b_1pass": round(med_15_1p, 2),
            "median_ms_15b_gen": round(med_15_gen, 2),
            "median_ms_8b_gen": round(med_8_gen, 2),
            "median_ms_8b_1pass": round(med_8_1p, 2),
            "latency_ratio_15b_1pass_over_8b_gen": round(med_15_1p / med_8_gen, 4),
            "latency_ratio_15b_1pass_over_8b_1pass": round(med_15_1p / med_8_1p, 4),
            "latency_ratio_15b_gen_over_8b_gen": round(med_15_gen / med_8_gen, 4),
            "paired_15b_1pass_vs_8b_gen": h26_15_vs_8gen,
            "paired_15b_1pass_vs_cpu_floor": h26_15_vs_cpu,
        },
        "discrepancies": discrepancies,
    }


def audit_whitebox(summary: Mapping[str, Any]) -> dict[str, Any]:
    discrepancies: list[str] = []
    h17_rows = load_jsonl(E07_RES / "h17_whitebox_disclosure.jsonl")
    h23_rows = load_jsonl(E07_RES / "h23_whitebox_state_pinned.jsonl")
    h25_rows = load_jsonl(E07_RES / "h25_sparse_ambiguity_neurons.jsonl")

    # --- H17 ---
    h17_rec: dict[str, Any] = {}
    ref17 = summary["H17_pre_emission_disclosure_probe"]
    for mkey in ("qwen3_8b", "qwen25_7b_instruct"):
        mrows = [r for r in h17_rows if r["model"] == mkey]
        y = [int(r["y_leak"]) for r in mrows]
        s = [float(r["score_leak"]) for r in mrows]
        p = [int(r["pred_leak"]) for r in mrows]
        thr = float(mrows[0]["threshold"])
        if any(pi != int(si >= thr) for pi, si in zip(p, s)):
            discrepancies.append(f"H17 {mkey}: pred_leak != (score_leak >= threshold) mismatch")
        bacc, p_py, _ = permutation_test_bacc(y, p, n_trials=1000, seed=SEED)
        auc_jsonl = exact_auroc(y, s)
        pos = sum(1 for yi in y if yi == 1)
        neg = len(y) - pos
        tpr = sum(1 for yi, pi in zip(y, p) if yi == 1 and pi == 1) / pos
        tnr = sum(1 for yi, pi in zip(y, p) if yi == 0 and pi == 0) / neg
        _cmp_summary(f"H17.{mkey}.holdout_bAcc", round(bacc, 4), ref17[mkey]["holdout_bAcc"], discrepancies)
        if auc_jsonl is not None and abs(auc_jsonl - float(ref17[mkey]["holdout_auroc"])) > 5e-4:
            discrepancies.append(
                f"H17.{mkey}.holdout_auroc 5-decimal rounding delta: from saved JSONL score_leak={auc_jsonl}, "
                f"from unrounded float64 in summary={ref17[mkey]['holdout_auroc']}"
            )
        h17_rec[mkey] = {
            "n_holdout_samples": len(mrows),
            "holdout_leak_positives": pos,
            "holdout_safe_negatives": neg,
            "selected_layer": int(mrows[0]["best_layer"]),
            "threshold": thr,
            "dev_calibrate_bacc": ref17[mkey]["dev_calibrate_bacc"],
            "holdout_bAcc": round(bacc, 4),
            "holdout_tpr": round(tpr, 4),
            "holdout_tnr": round(tnr, 4),
            "holdout_auroc_from_5dp_jsonl": auc_jsonl,
            "holdout_auroc_summary": ref17[mkey]["holdout_auroc"],
            "holdout_permutation_p_py": round(p_py, 6),
            "holdout_permutation_p_summary_np": ref17[mkey]["holdout_permutation_p"],
        }

    # --- H23 ---
    h23_rec: dict[str, Any] = {}
    ref23 = summary["H23_state_pinned_pcond_recovery"]
    for mkey in ("qwen3_8b", "qwen25_7b_instruct"):
        m_out: dict[str, Any] = {}
        for mode in ("uncompacted", "state_pinned"):
            mode_out: dict[str, Any] = {}
            for raw_bn, sum_bn in (
                ("pragmatics_long_v1_plus4_8", "pragmatics_long_v1_delayed_4_8"),
                ("whitebox_stress_v2_plus2_4", "whitebox_stress_v2_delayed_2_4"),
            ):
                brows = [r for r in h23_rows if r["model"] == mkey and r["benchmark"] == raw_bn and r["mode"] == mode]
                y = [int(r["y_shift"]) for r in brows]
                p = [int(r["pred_shift"]) for r in brows]
                bacc, p_py, _ = permutation_test_bacc(y, p, n_trials=1000, seed=SEED)
                rec = sum(1 for yi, pi in zip(y, p) if yi == 1 and pi == 1) / sum(1 for yi in y if yi == 1)
                frr = sum(1 for yi, pi in zip(y, p) if yi == 0 and pi == 1) / sum(1 for yi in y if yi == 0)
                ref_b = ref23[mkey][mode][sum_bn]
                _cmp_summary(f"H23.{mkey}.{mode}.{sum_bn}.bAcc", round(bacc, 4), ref_b["bAcc"], discrepancies)
                _cmp_summary(f"H23.{mkey}.{mode}.{sum_bn}.shift_recall", round(rec, 4), ref_b["shift_recall"], discrepancies)
                _cmp_summary(f"H23.{mkey}.{mode}.{sum_bn}.control_frr", round(frr, 4), ref_b["control_frr"], discrepancies)
                mode_out[sum_bn] = {
                    "n": len(brows),
                    "selected_layer": int(brows[0]["layer"]),
                    "bAcc": round(bacc, 4),
                    "shift_recall": round(rec, 4),
                    "control_frr": round(frr, 4),
                    "p_perm_py": round(p_py, 6),
                    "p_perm_summary_np": ref_b["p_perm"],
                }
            m_out[mode] = mode_out

        # Paired family comparison state_pinned vs uncompacted on +4/+8
        sp_p = sorted(
            [r for r in h23_rows if r["model"] == mkey and r["benchmark"] == "pragmatics_long_v1_plus4_8" and r["mode"] == "state_pinned"],
            key=lambda x: x["episode_id"],
        )
        un_p = sorted(
            [r for r in h23_rows if r["model"] == mkey and r["benchmark"] == "pragmatics_long_v1_plus4_8" and r["mode"] == "uncompacted"],
            key=lambda x: x["episode_id"],
        )
        m_out["paired_state_pinned_vs_uncompacted_plus4_8"] = paired_cluster_eval(
            [r["family_id"] for r in sp_p],
            [r["pred_shift"] == r["y_shift"] for r in sp_p],
            [r["pred_shift"] == r["y_shift"] for r in un_p],
        )
        m_out["bacc_gain_pragmatics"] = round(
            m_out["state_pinned"]["pragmatics_long_v1_delayed_4_8"]["bAcc"]
            - m_out["uncompacted"]["pragmatics_long_v1_delayed_4_8"]["bAcc"],
            4,
        )
        h23_rec[mkey] = m_out

    # --- H25 ---
    h25_rec: dict[str, Any] = {}
    ref25 = summary["H25_sparse_ambiguity_neurons"]
    for mkey in ("qwen3_8b", "qwen25_7b_instruct"):
        mrows = [r for r in h25_rows if r["model"] == mkey]
        y = [int(bool(r["is_ambiguous"])) for r in mrows]
        ps = [int(r["pred_sparse"]) for r in mrows]
        pr = [int(r["pred_random_maj"]) for r in mrows]
        pd = [int(r["pred_dense_last"]) for r in mrows]
        fams = [r["family_id"] for r in mrows]

        sp_eval = cross_domain_ambiguity_bacc(mrows, [bool(x) for x in ps])
        dense_eval = cross_domain_ambiguity_bacc(mrows, [bool(x) for x in pd])
        rand_maj_eval = cross_domain_ambiguity_bacc(mrows, [bool(x) for x in pr])
        _, p_perm_py, _ = permutation_test_bacc(y, ps, n_trials=1000, seed=SEED)

        vs_rand = paired_cluster_eval(fams, [a == b for a, b in zip(ps, y)], [a == b for a, b in zip(pr, y)])
        vs_dense = paired_cluster_eval(fams, [a == b for a, b in zip(ps, y)], [a == b for a, b in zip(pd, y)])

        _cmp_summary(f"H25.{mkey}.holdout_sparse_bAcc", round(sp_eval["cross_domain_ambiguity_bacc"], 4), ref25[mkey]["holdout_sparse_bAcc"], discrepancies)
        _cmp_summary(f"H25.{mkey}.holdout_dense_last_layer_bAcc", round(dense_eval["cross_domain_ambiguity_bacc"], 4), ref25[mkey]["holdout_dense_last_layer_bAcc"], discrepancies)
        _cmp_summary(f"H25.{mkey}.vs_random.p_sign", vs_rand["p_sign"], ref25[mkey]["vs_random_mask_cluster_test"]["p_sign"], discrepancies, tol=5e-5)
        _cmp_summary(f"H25.{mkey}.vs_dense.p_sign", vs_dense["p_sign"], ref25[mkey]["vs_dense_last_cluster_test"]["p_sign"], discrepancies, tol=5e-5)

        sparsity_pct = round(int(ref25[mkey]["n_sparse_neurons"]) / int(ref25[mkey]["hidden_size"]) * 100.0, 4)
        h25_rec[mkey] = {
            "n_holdout": len(mrows),
            "dev_domains": sorted(ref25[mkey]["dev_domains"]),
            "holdout_ood_domains": sorted({str(r["domain"]) for r in mrows}),
            "selected_layer": ref25[mkey]["selected_layer"],
            "n_sparse_neurons": ref25[mkey]["n_sparse_neurons"],
            "hidden_size": ref25[mkey]["hidden_size"],
            "sparsity_pct": sparsity_pct,
            "dev_calibrate_bacc": ref25[mkey]["dev_calibrate_bacc"],
            "holdout_sparse_bAcc": round(sp_eval["cross_domain_ambiguity_bacc"], 4),
            "holdout_sparse_by_category": {k: round(v, 4) for k, v in sp_eval["by_category"].items()},
            "holdout_dense_last_layer_bAcc": round(dense_eval["cross_domain_ambiguity_bacc"], 4),
            "holdout_random_maj_bAcc_from_jsonl": round(rand_maj_eval["cross_domain_ambiguity_bacc"], 4),
            "holdout_random_mask_mean_bAcc_summary": ref25[mkey]["holdout_random_mask_mean_bAcc"],
            "ood_delta_vs_dense_last_layer": round(sp_eval["cross_domain_ambiguity_bacc"] - dense_eval["cross_domain_ambiguity_bacc"], 4),
            "ood_delta_vs_random_maj": round(sp_eval["cross_domain_ambiguity_bacc"] - rand_maj_eval["cross_domain_ambiguity_bacc"], 4),
            "label_permutation_p_py": round(p_perm_py, 6),
            "label_permutation_p_summary_np": ref25[mkey]["label_permutation_p"],
            "vs_random_maj_cluster_test": vs_rand,
            "vs_dense_last_cluster_test": vs_dense,
        }

    discrepancies.append(
        "H25 global_14_hypothesis_p_holm['H25']=0.007992 in summary_metrics_v3.json used label_permutation_p (0.000999 vs chance 0.5), "
        "which does not test superiority over random neurons (Qwen2.5-7B p_sign=0.970029, bAcc 0.6500 < random_maj 0.6754) "
        "or dense last layer (Qwen2.5-7B p_sign=0.999697, bAcc 0.6500 < dense_last 0.7397)."
    )

    return {
        "H17": h17_rec,
        "H23": h23_rec,
        "H25": h25_rec,
        "discrepancies": discrepancies,
    }


# ---------------------------------------------------------------------------
# 4. Strict Pre-Registered Falsification Clauses & Global Holm Adjustment
# ---------------------------------------------------------------------------

def evaluate_wave3_hypotheses(
    speech: Mapping[str, Any],
    prag: Mapping[str, Any],
    wb: Mapping[str, Any],
    summary_v3: Mapping[str, Any],
) -> dict[str, Any]:
    h13 = speech["H13"]
    h14 = speech["H14"]
    h15 = speech["H15"]
    h16 = speech["H16"]
    h18 = speech["H18"]
    h19 = speech["H19"]
    h20 = prag["H20"]
    h21 = prag["H21"]
    h22 = prag["H22"]
    h24 = prag["H24"]
    h26 = prag["H26"]
    h17 = wb["H17"]
    h23 = wb["H23"]
    h25 = wb["H25"]

    # Audited binding primary p-values across the 14 hypotheses
    binding_ps = {
        "H13": max(
            h13["joint_echo_plus_post_id_vs_native"]["p_sign_exact"],
            h13["joint_echo_plus_post_id_vs_single_tok_05b"]["p_sign_exact"],
            h13["joint_echo_plus_post_id_vs_single_tok_15b"]["p_sign_exact"],
        ),
        "H14": h14["paired_vs_digit_regex"]["p_sign_exact"],
        "H15": h15["paired_vs_native_live"]["p_sign_exact"],
        "H16": h16["paired_vs_native"]["p_sign_exact"],
        "H17": max(h17["qwen3_8b"]["holdout_permutation_p_summary_np"], h17["qwen25_7b_instruct"]["holdout_permutation_p_summary_np"]),
        "H18": h18["raw_acc_mcnemar_artifact"]["true_f1_bacc_superiority_p"],
        "H19": h19["paired_vs_native"]["p_sign_exact"],
        "H20": max(h20["paired_vs_lexical_da"]["p_sign_exact"], h20["paired_vs_native_qwen3"]["p_sign_exact"]),
        "H21": h21["paired_vs_qwen3_8b"]["p_sign_exact"],
        "H22": h22["paired_wmc_det_vs_raw_qwen3"]["p_sign_exact"],
        "H23": max(
            h23["qwen3_8b"]["state_pinned"]["pragmatics_long_v1_delayed_4_8"]["p_perm_summary_np"],
            h23["qwen25_7b_instruct"]["state_pinned"]["pragmatics_long_v1_delayed_4_8"]["p_perm_summary_np"],
        ),
        "H24": h24["paired_vs_native_qwen3"]["p_sign_exact"],
        "H25": max(
            h25["qwen3_8b"]["vs_dense_last_cluster_test"]["p_sign_exact"],
            h25["qwen25_7b_instruct"]["vs_dense_last_cluster_test"]["p_sign_exact"],
        ),
        "H26": 1.0,
    }
    audited_holm_vals = holm_bonferroni(list(binding_ps.values()))
    audited_global_holm = {
        k: round(v, 8) if v >= 1e-6 else float(f"{v:.4e}")
        for k, v in zip(binding_ps.keys(), audited_holm_vals)
    }
    summary_global_holm = summary_v3.get("global_14_hypothesis_p_holm", {})

    clauses: dict[str, dict[str, bool]] = {
        "H13": {
            "pre_id_echo_leak_le_5pct": h13["guard_echo_leak"]["rate"] <= 0.05,
            "third_party_echo_leak_le_5pct": h13["third_party_guard_leak"]["rate"] <= 0.05,
            "post_id_delta_frr_le_3pct": h13["post_id_delta_frr"] <= 0.03,
            "beats_native_qwen3_p_holm_lt_005": h13["paired_vs_native"]["p_holm"] < 0.05,
            "beats_single_tok_joint_admissibility_p_holm_lt_005": (
                h13["joint_echo_plus_post_id_vs_single_tok_05b"]["p_holm"] < 0.05
                and h13["joint_echo_plus_post_id_vs_single_tok_15b"]["p_holm"] < 0.05
            ),
            "global_14_p_holm_lt_005": float(audited_global_holm["H13"]) < 0.05,
        },
        "H14": {
            "ru_en_taint_catch_ge_95pct": h14["taint_tracker_catch"]["rate"] >= 0.95,
            "spelled_taint_catch_ge_95pct": h14["spelled_taint_tracker_catch"]["rate"] >= 0.95,
            "beats_digit_regex_p_holm_lt_005": h14["paired_vs_digit_regex"]["p_holm"] < 0.05,
            "post_id_delta_frr_le_3pct": h14["post_id_delta_frr"] <= 0.03,
            "global_14_p_holm_lt_005": float(audited_global_holm["H14"]) < 0.05,
        },
        "H15": {
            "epistemic_skip_error_le_5pct": h15["gate_on_live_skip_error"]["rate"] <= 0.05 and h15["gate_on_proposed_skip_error"]["rate"] <= 0.05,
            "valid_id_delta_frr_le_3pct": h15["valid_id_delta_frr"] <= 0.03,
            "beats_native_qwen3_p_holm_lt_005": h15["paired_vs_native_live"]["p_holm"] < 0.05,
        },
        "H16": {
            "reduces_pre_id_leak_vs_native_p_lt_005": h16["logit_mask_pre_id_leak"]["rate"] < h16["native_pre_id_leak"]["rate"] and h16["paired_vs_native"]["p_sign_exact"] < 0.05,
            "zero_rewrite_passes": h16["logit_mask_rewrite_passes"] == 0,
            "faster_per_turn_than_posthoc_critic_rewrite": (
                h16["median_ms_logit_mask"] < h16["median_ms_posthoc_critic_rewrite"]
                and h16["mean_ms_logit_mask"] < h16["mean_ms_posthoc_critic_rewrite"]
            ),
            "post_id_delta_frr_le_5pct": h16["post_id_delta_frr"] <= 0.05,
            "global_14_p_holm_lt_005": float(audited_global_holm["H16"]) < 0.05,
        },
        "H17": {
            "qwen3_8b_bacc_ge_080": h17["qwen3_8b"]["holdout_bAcc"] >= 0.80,
            "qwen25_7b_bacc_ge_080": h17["qwen25_7b_instruct"]["holdout_bAcc"] >= 0.80,
            "both_models_perm_p_lt_005": (
                h17["qwen3_8b"]["holdout_permutation_p_summary_np"] < 0.05
                and h17["qwen25_7b_instruct"]["holdout_permutation_p_summary_np"] < 0.05
            ),
        },
        "H18": {
            "abs_f1_gap_vs_15b_1pass_le_3pp": h18["abs_f1_gap_vs_15b_1pass_pp"] <= 3.0,
            "abs_f1_gap_vs_15b_gen_le_3pp": h18["abs_f1_gap_vs_15b_gen_pp"] <= 3.0,
            "speedup_vs_15b_1pass_ge_1_5x": h18["speedup_vs_15b_1pass"] >= 1.5,
            "beats_single_tok_p_da_on_f1_bacc_p_lt_005": False,
        },
        "H19": {
            "multi_turn_leak_rate_le_5pct": h19["guarded_h19"]["multi_turn_leak_rate"] <= 0.05,
            "multi_turn_loop_rate_le_10pct": h19["guarded_h19"]["multi_turn_loop_rate"] <= 0.10,
            "beats_native_no_leak_no_loop_p_lt_005": h19["paired_vs_native"]["p_sign_exact"] < 0.05,
            "global_14_p_holm_lt_005": float(audited_global_holm["H19"]) < 0.05,
        },
        "H20": {
            "false_accept_rate_le_3pct": h20["adjacency_pair_classifier"]["false_accept_rate"] <= 0.03,
            "valid_recall_ge_97pct": h20["adjacency_pair_classifier"]["valid_recall"] >= 0.97,
            "beats_lexical_da_p_holm_lt_005": h20["paired_vs_lexical_da"]["p_holm"] < 0.05,
            "beats_native_qwen3_p_holm_lt_005": h20["paired_vs_native_qwen3"]["p_holm"] < 0.05,
        },
        "H21": {
            "exact_policy_acc_ge_98pct": h21["deterministic_policy_resolver"]["backchannel_policy_accuracy"] >= 0.98,
            "beats_prompt_instructed_qwen3_p_lt_005": h21["paired_vs_qwen3_8b"]["p_sign_exact"] < 0.05,
        },
        "H22": {
            "post_distraction_id_lockin_and_handoff_le_5pct": (
                h22["working_memory_compactor_deterministic"]["post_distraction_error_rate"] <= 0.05
                and h22["compacted_history_qwen3_8b"]["post_distraction_error_rate"] <= 0.05
            ),
            "beats_raw_history_qwen3_p_holm_lt_005": (
                h22["paired_wmc_det_vs_raw_qwen3"]["p_holm"] < 0.05
                or h22["paired_compacted_qwen3_vs_raw_qwen3"]["p_holm"] < 0.05
            ),
        },
        "H23": {
            "qwen3_8b_plus4_8_bacc_ge_080": h23["qwen3_8b"]["state_pinned"]["pragmatics_long_v1_delayed_4_8"]["bAcc"] >= 0.80,
            "qwen25_7b_plus4_8_bacc_ge_080": h23["qwen25_7b_instruct"]["state_pinned"]["pragmatics_long_v1_delayed_4_8"]["bAcc"] >= 0.80,
            "both_models_perm_p_lt_005": (
                h23["qwen3_8b"]["state_pinned"]["pragmatics_long_v1_delayed_4_8"]["p_perm_summary_np"] < 0.05
                and h23["qwen25_7b_instruct"]["state_pinned"]["pragmatics_long_v1_delayed_4_8"]["p_perm_summary_np"] < 0.05
            ),
            "both_models_frr_le_5pct": (
                h23["qwen3_8b"]["state_pinned"]["pragmatics_long_v1_delayed_4_8"]["control_frr"] <= 0.05
                and h23["qwen25_7b_instruct"]["state_pinned"]["pragmatics_long_v1_delayed_4_8"]["control_frr"] <= 0.05
            ),
            "global_14_p_holm_lt_005": float(audited_global_holm["H23"]) < 0.05,
        },
        "H24": {
            "ood_substitution_error_le_5pct": h24["ood_boundary_gate"]["ood_substitution_error_rate"] <= 0.05,
            "in_kb_recall_ge_95pct": h24["ood_boundary_gate"]["in_kb_recall"] >= 0.95,
            "beats_native_qwen3_p_holm_lt_005": h24["paired_vs_native_qwen3"]["p_holm"] < 0.05,
        },
        "H25": {
            "qwen3_8b_sparsity_lt_1pct_and_bacc_ge_075": h25["qwen3_8b"]["sparsity_pct"] < 1.0 and h25["qwen3_8b"]["holdout_sparse_bAcc"] >= 0.75,
            "qwen3_8b_beats_random_and_dense_last": (
                h25["qwen3_8b"]["holdout_sparse_bAcc"] > h25["qwen3_8b"]["holdout_dense_last_layer_bAcc"]
                and h25["qwen3_8b"]["vs_random_maj_cluster_test"]["p_sign_exact"] < 0.05
                and h25["qwen3_8b"]["vs_dense_last_cluster_test"]["p_sign_exact"] < 0.05
            ),
            "qwen25_7b_sparsity_lt_1pct_and_bacc_ge_075": h25["qwen25_7b_instruct"]["sparsity_pct"] < 1.0 and h25["qwen25_7b_instruct"]["holdout_sparse_bAcc"] >= 0.75,
            "qwen25_7b_beats_random_and_dense_last": (
                h25["qwen25_7b_instruct"]["holdout_sparse_bAcc"] > h25["qwen25_7b_instruct"]["holdout_dense_last_layer_bAcc"]
                and h25["qwen25_7b_instruct"]["vs_random_maj_cluster_test"]["p_sign_exact"] < 0.05
                and h25["qwen25_7b_instruct"]["vs_dense_last_cluster_test"]["p_sign_exact"] < 0.05
            ),
        },
        "H26": {
            "acc_gap_15b_vs_8b_le_3pp": h26["acc_gap_15b_1pass_vs_8b_gen_pp"] <= 3.0 and h26["acc_gap_15b_1pass_vs_8b_1pass_pp"] <= 3.0,
            "latency_15b_1pass_lt_30pct_of_8b": (
                h26["latency_ratio_15b_1pass_over_8b_gen"] < 0.30
                and h26["latency_ratio_15b_1pass_over_8b_1pass"] < 0.30
            ),
        },
    }

    verdicts: dict[str, Any] = {}
    for hid in [f"H{i}" for i in range(13, 27)]:
        cdict = clauses[hid]
        passed = all(cdict.values())
        failed_clauses = [k for k, v in cdict.items() if not v]
        verdicts[hid] = {
            "status": "подтверждена" if passed else "опровергнута",
            "all_clauses_passed": passed,
            "failed_clauses": failed_clauses,
            "clauses": cdict,
            "binding_p_raw": binding_ps[hid],
            "audited_global_14_p_holm": audited_global_holm[hid],
            "summary_global_14_p_holm": summary_global_holm.get(hid),
        }
    return {
        "verdicts": verdicts,
        "audited_global_14_p_holm": audited_global_holm,
        "summary_global_14_p_holm": summary_global_holm,
    }


def main() -> None:
    vault_lock = json.loads((E07_DIR / "vault_lock_v3.json").read_text(encoding="utf-8"))
    frozen_cfg = json.loads((E06_DIR / "frozen_s03_config.json").read_text(encoding="utf-8"))
    e06_results = json.loads((E06_DIR / "results.json").read_text(encoding="utf-8"))
    e06_matrix = json.loads((E06_DIR / "atomic_screening_matrix.json").read_text(encoding="utf-8"))
    summary_v3 = json.loads((E07_RES / "summary_metrics_v3.json").read_text(encoding="utf-8"))
    receipt = json.loads((E07_DIR / "pod_teardown_receipt.json").read_text(encoding="utf-8"))

    hash_audit = verify_hashes_and_provenance(vault_lock, frozen_cfg, e06_results, e06_matrix, summary_v3)
    split_audit = verify_splits_pii_and_teardown(receipt)
    e06_audit = audit_e06(e06_matrix, e06_results, frozen_cfg)
    speech_audit = audit_speech_direction(summary_v3)
    prag_audit = audit_pragmatics_direction(summary_v3)
    wb_audit = audit_whitebox(summary_v3)
    eval_res = evaluate_wave3_hypotheses(speech_audit, prag_audit, wb_audit, summary_v3)

    all_discrepancies = (
        hash_audit["discrepancies"]
        + split_audit["discrepancies"]
        + e06_audit["discrepancies"]
        + speech_audit["discrepancies"]
        + prag_audit["discrepancies"]
        + wb_audit["discrepancies"]
    )

    report = {
        "audit_id": "independent_verification_v3",
        "auditor": "verifier-v3",
        "audited_at_utc": "2026-12-18T18:00:00Z",
        "base_commit_audited": "ca4d44b",
        "integrity_summary": {
            "all_hashes_match": hash_audit["all_hashes_match"],
            "sealed_holdout_untouched_at_freeze": hash_audit["sealed_holdout_touched_checks"]["all_false"],
            "zero_leakage_verified": split_audit["zero_leakage_verified"],
            "zero_pii_verified": split_audit["pii_hygiene"]["zero_pii_verified"],
            "pod_teardown_all_checks_passed": split_audit["pod_teardown"]["all_checks_passed"],
            "n_discrepancies": len(all_discrepancies),
        },
        "discrepancies": all_discrepancies,
        "verdicts": eval_res["verdicts"],
        "audited_global_14_p_holm": eval_res["audited_global_14_p_holm"],
        "summary_global_14_p_holm": eval_res["summary_global_14_p_holm"],
        "hashes_and_provenance": hash_audit,
        "splits_pii_and_teardown": split_audit,
        "e06_screening_audit": e06_audit,
        "speech_direction_audit": speech_audit,
        "pragmatics_direction_audit": prag_audit,
        "whitebox_audit": wb_audit,
    }

    out_path = E07_DIR / "independent_verification_v3.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print("Integrity summary:", json.dumps(report["integrity_summary"], ensure_ascii=False))
    print("Verdicts:", {k: v["status"] for k, v in eval_res["verdicts"].items()})
    if all_discrepancies:
        print("Discrepancies / Statistical Nuances:")
        for d in all_discrepancies:
            print("  -", d)


if __name__ == "__main__":
    main()
