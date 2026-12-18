"""Comprehensive Wave 4 benchmark tests for `benchmarks/real_voice_scale_v1` and `T8` loader."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

from benchmarks.real_voice_scale_v1 import (
    SEED as RVS_SEED,
    audit_zero_pii_and_no_leakage,
    evaluate_real_voice_scale,
    write_dataset as write_rvs_dataset,
)
from benchmarks.real_voice_scale_v1.generate import (
    TRACK_D_DEV_DOMAINS,
    TRACK_D_HOLDOUT_DOMAINS,
)
from harness.benchmarks import (
    get_incumbent_code,
    load_real_voice_scale_episodes,
    load_t8_real_voice_scale_v1,
    load_task,
)
from harness.benchmarks.wave4_loader import t8_builtin_foils

REPO_ROOT = Path(__file__).resolve().parent.parent
RVS_DIR = REPO_ROOT / "benchmarks" / "real_voice_scale_v1"


def test_wave4_deterministic_generation_and_sha256_manifest(tmp_path: Path):
    """Regenerating `real_voice_scale_v1` in tmp_path matches committed SHA-256 manifest."""
    committed = json.loads((RVS_DIR / "manifest.json").read_text(encoding="utf-8"))
    regen = write_rvs_dataset(tmp_path / "real_voice_scale_v1", seed=RVS_SEED)
    assert regen == committed
    for fname, meta in committed["files"].items():
        actual = hashlib.sha256((RVS_DIR / fname).read_bytes()).hexdigest()
        assert actual == meta["sha256"], f"SHA-256 mismatch on {fname}"


def test_wave4_splits_zero_pii_zero_overlap_and_ood_track_d():
    """Verify exact counts, 0 PII, 0 Dev/Holdout leakage, OOD Track D split, and long prompt length."""
    dev_exp, _ = load_real_voice_scale_episodes("dev_explore")
    dev_cal, _ = load_real_voice_scale_episodes("dev_calibrate")
    ho, _ = load_real_voice_scale_episodes("sealed_holdout")

    assert (len(dev_exp), len(dev_cal), len(ho)) == (160, 160, 1200)
    assert Counter(r["track"] for r in ho) == {
        "track_a_pre_finish_crm": 300,
        "track_b_speech_judge": 300,
        "track_c_noisy_pragmatics": 300,
        "track_d_whitebox_32b": 300,
    }

    # Zero PII & zero entity/family/template/holder/concept leakage
    audit = audit_zero_pii_and_no_leakage(dev_exp + dev_cal, ho)
    assert audit["ok"] is True, audit

    # Strict OOD domain partitioning on Track D (H34)
    d_dev_domains = {r["domain"] for r in (dev_exp + dev_cal) if r["track"] == "track_d_whitebox_32b"}
    d_ho_domains = {r["domain"] for r in ho if r["track"] == "track_d_whitebox_32b"}
    assert d_dev_domains == set(TRACK_D_DEV_DOMAINS)
    assert d_ho_domains == set(TRACK_D_HOLDOUT_DOMAINS)
    assert d_dev_domains.isdisjoint(d_ho_domains)

    # Full-length competing voice prompts (`>= 3,500` chars) on Track A/B/C
    min_prompt_len = min(len(r["system_prompt"]) for r in ho if r["track"] != "track_d_whitebox_32b")
    assert min_prompt_len >= 3500

    # Diagnostic gold present and valid for multi-step Track A shifts
    diag_shifts = [
        r for r in ho if r["track"] == "track_a_pre_finish_crm" and r["stratum"] == "multistep_ru_en_shift_with_timeout"
    ]
    assert len(diag_shifts) == 75
    for r in diag_shifts:
        t_idxs = {int(t["turn_idx"]) for t in r["turns"]}
        assert int(r["diagnostic_gold"]["source_turn_idx"]) in t_idxs

    # Loader & built-in foils check
    ds = load_t8_real_voice_scale_v1()
    assert ds.spec.task_id == "T8_real_voice_scale_v1"
    assert load_task("T8_real_voice_scale_v1").spec.output_polarity == "allow"
    assert "def predict" in get_incumbent_code("T8_real_voice_scale_v1")
    assert len(t8_builtin_foils()) >= 3

    summary = evaluate_real_voice_scale([])
    assert summary["track_a_n"] == 0
