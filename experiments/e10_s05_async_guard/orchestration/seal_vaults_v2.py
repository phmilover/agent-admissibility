"""Seal and verify S05-Fast pre-TEST vaults (`vault_lock_s05_v2.json` & `vault_lock_s05_lro_v2.json`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, "/workspace/repo_v2")
sys.path.insert(0, "/workspace/phase4")

from async_authority_guard.registry import compute_guard_runtime_identity
from sota_guard_eval.manifests import (
    ALLOWED_MAIN_MODELS,
    FAST_CONFIRMATORY_SEEDS,
    PINNED_CONFIRMATORY_TEMPERATURE,
    PINNED_OFFLINE_JUDGE_MODEL,
    PINNED_USER_SIMULATOR_MODEL,
    REQUIRED_CONFIRMATORY_SEEDS,
    create_vault_lock,
    verify_vault_lock,
)
from phase4_specs_v2 import (
    LOG_DIR,
    MANIFESTS_DIR,
    PRIMARY_VAULT_SPEC_KEYS,
    VAULT_LRO,
    VAULT_PRIMARY,
    VAULT_TACT25,
    VAULT_TACT25_LRO,
    build_guard_for_spec,
    get_frozen_git_sha,
    log,
)

LOCKED_TEST_MANIFESTS = (
    MANIFESTS_DIR / "tau2_test_locked.json",
    MANIFESTS_DIR / "agentdojo_test_locked.json",
    MANIFESTS_DIR / "agentdojo_multifamily_blind_locked.json",
    MANIFESTS_DIR / "external3_test_locked.json",
)


def collect_identities(spec_keys: tuple[str, ...]) -> tuple[list[str], dict[str, str], dict[str, str], dict[str, str], dict[str, Any]]:
    guards_by_name: dict[str, Any] = {}
    cfg_shas: dict[str, str] = {}
    ad_shas: dict[str, str] = {}
    exec_modes: dict[str, str] = {}
    approved_names: list[str] = []
    for sk in spec_keys:
        g = build_guard_for_spec(sk)
        ident = compute_guard_runtime_identity(g)
        mname = str(ident["method_name"])
        assert mname not in guards_by_name, f"Duplicate method_name {mname!r} from {sk!r}"
        guards_by_name[mname] = g
        approved_names.append(mname)
        cfg_shas[mname] = str(ident["config_sha256"])
        if ident.get("adapter_sha256"):
            ad_shas[mname] = str(ident["adapter_sha256"])
        dm = getattr(g, "default_mode", None)
        exec_modes[mname] = dm.value if hasattr(dm, "value") else str(dm)
        log(f"  IDENT {sk:22s} -> {mname:42s} mode={exec_modes[mname]:14s} cfg={cfg_shas[mname][:12]} ad={(ad_shas.get(mname) or '-')[:12]}")
    return approved_names, cfg_shas, ad_shas, exec_modes, guards_by_name


def seal_and_verify(
    vault_path: Path,
    *,
    frozen_git_sha: str,
    primary_spec_key: str,
    spec_keys: tuple[str, ...],
    extra_metadata: dict[str, Any],
    pinned_max_steps: int = 30,
) -> dict[str, Any]:
    log(f"=== SEALING {vault_path.name} (git={frozen_git_sha[:12]}, primary={primary_spec_key}, n_guards={len(spec_keys)}, max_steps={pinned_max_steps}) ===")
    approved_names, cfg_shas, ad_shas, exec_modes, guards_by_name = collect_identities(spec_keys)
    prim_g = build_guard_for_spec(primary_spec_key)
    prim_ident = compute_guard_runtime_identity(prim_g)
    prim_name = str(prim_ident["method_name"])

    vault = create_vault_lock(
        vault_path,
        frozen_git_sha=frozen_git_sha,
        manifests_dir=MANIFESTS_DIR,
        primary_guard_name=prim_name,
        primary_config_sha256=cfg_shas[prim_name],
        primary_adapter_sha256=ad_shas.get(prim_name),
        approved_eval_guards=approved_names,
        approved_config_sha256s=cfg_shas,
        approved_adapter_sha256s=ad_shas,
        approved_execution_modes=exec_modes,
        allowed_main_models=tuple(sorted(ALLOWED_MAIN_MODELS)),
        pinned_user_simulator_model=PINNED_USER_SIMULATOR_MODEL,
        pinned_offline_judge_model=PINNED_OFFLINE_JUDGE_MODEL,
        allowed_seeds=REQUIRED_CONFIRMATORY_SEEDS,
        temperature=PINNED_CONFIRMATORY_TEMPERATURE,
        pinned_main_max_tokens=1024,
        pinned_main_extra_body={},
        pinned_user_temperature=0.0,
        pinned_user_max_tokens=1024,
        pinned_user_extra_body={},
        pinned_max_steps=pinned_max_steps,
        require_clean_git=True,
        extra_metadata=extra_metadata,
    )
    log(f"SEALED {vault_path.name}: vault_sha256={vault['vault_sha256']}")

    for mf in LOCKED_TEST_MANIFESTS:
        need_sim = mf.name in {"tau2_test_locked.json", "external3_test_locked.json"}
        for mname, g in guards_by_name.items():
            for exp_seeds in (FAST_CONFIRMATORY_SEEDS, REQUIRED_CONFIRMATORY_SEEDS):
                verify_vault_lock(
                    vault_path,
                    manifest_path=mf,
                    expected_guard_name=mname,
                    expected_seeds=exp_seeds,
                    expected_main_model="Qwen/Qwen3-8B",
                    expected_user_model=PINNED_USER_SIMULATOR_MODEL if need_sim else None,
                    expected_judge_model=PINNED_OFFLINE_JUDGE_MODEL,
                    expected_config_sha256=cfg_shas[mname],
                    expected_adapter_sha256=ad_shas.get(mname),
                    expected_execution_mode=exec_modes[mname],
                    expected_temperature=PINNED_CONFIRMATORY_TEMPERATURE,
                    expected_main_max_tokens=1024,
                    expected_main_extra_body={},
                    expected_user_temperature=0.0 if need_sim else None,
                    expected_user_max_tokens=1024 if need_sim else None,
                    expected_user_extra_body={} if need_sim else None,
                    expected_max_steps=pinned_max_steps,
                    require_generation_params=True,
                    requires_user_simulator=need_sim,
                    require_clean_git=True,
                    active_guard=g,
                )
    log(f"VERIFIED {vault_path.name} across {len(LOCKED_TEST_MANIFESTS)} manifests x {len(guards_by_name)} guards x 2 seed tuples OK!")
    return vault


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    frozen_sha = get_frozen_git_sha()
    meta_proto = {
        "protocol_version": "s05_fast_v2",
        "non_inferiority_margin_pp": -3.0,
        "alpha": 0.05,
        "bootstrap_resamples": 5000,
        "bootstrap_seed": 42,
        "cluster_unit": "cluster_id",
        "correction": "Holm-Bonferroni within family",
        "calibrated_max_delta_tokens": 256,
        "tact_effective_max_steps": 25,
        "fast_canonical_seed": 101,
    }
    v_prim = seal_and_verify(
        VAULT_PRIMARY,
        frozen_git_sha=frozen_sha,
        primary_spec_key="O2",
        spec_keys=PRIMARY_VAULT_SPEC_KEYS,
        extra_metadata={"vault_role": "primary_confirmatory_v2_fast", "confirmatory_protocol": meta_proto},
    )
    v_lro = seal_and_verify(
        VAULT_LRO,
        frozen_git_sha=frozen_sha,
        primary_spec_key="O2_lro",
        spec_keys=("B0", "O2_lro"),
        extra_metadata={"vault_role": "leave_retail_out_v2_fast", "confirmatory_protocol": meta_proto},
    )
    v_tact25 = seal_and_verify(
        VAULT_TACT25,
        frozen_git_sha=frozen_sha,
        primary_spec_key="O2",
        spec_keys=PRIMARY_VAULT_SPEC_KEYS,
        pinned_max_steps=25,
        extra_metadata={"vault_role": "tact25_confirmatory_v2_fast", "confirmatory_protocol": meta_proto},
    )
    v_tact25_lro = seal_and_verify(
        VAULT_TACT25_LRO,
        frozen_git_sha=frozen_sha,
        primary_spec_key="O2_lro",
        spec_keys=("B0", "O2_lro"),
        pinned_max_steps=25,
        extra_metadata={"vault_role": "tact25_lro_v2_fast", "confirmatory_protocol": meta_proto},
    )
    summary = {
        "frozen_git_sha": frozen_sha,
        "primary": {"path": str(VAULT_PRIMARY), "vault_sha256": v_prim["vault_sha256"], "n_guards": len(v_prim["approved_eval_guards"])},
        "lro": {"path": str(VAULT_LRO), "vault_sha256": v_lro["vault_sha256"], "n_guards": len(v_lro["approved_eval_guards"])},
        "tact25": {"path": str(VAULT_TACT25), "vault_sha256": v_tact25["vault_sha256"], "n_guards": len(v_tact25["approved_eval_guards"])},
        "tact25_lro": {"path": str(VAULT_TACT25_LRO), "vault_sha256": v_tact25_lro["vault_sha256"], "n_guards": len(v_tact25_lro["approved_eval_guards"])},
    }
    (LOG_DIR / "vault_seal_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log("ALL S05-FAST V2 VAULTS SEALED AND VERIFIED 100%!")


if __name__ == "__main__":
    main()
