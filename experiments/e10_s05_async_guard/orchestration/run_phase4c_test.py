"""Phase 4C Locked TEST GPU Rollouts (76-Run KV-Balanced Schedule: C1a-1/C1a-2/C1b/C1c-1/C1c-2/C2/C3)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any

import pynvml

sys.path.insert(0, "/workspace/phase4")
from phase4_specs import (
    BASE_ENV,
    JUDGE_MODEL,
    LOG_DIR,
    MAIN_HERMES8B,
    MAIN_QWEN30B,
    MAIN_QWEN8B,
    MAIN_QWEN8B_REV,
    MANIFESTS_DIR,
    PERSISTENT_PIDS_FILE,
    PY,
    Q17_MODEL,
    Q17_REV,
    Q4B_MODEL,
    Q4B_REV,
    TEST_DIR,
    USER_MODEL,
    VAULT_DEDUP,
    VAULT_LRO,
    VAULT_PRIMARY,
    cli_guard_args_for_spec,
    compute_mem_frac,
    kill_pg,
    kill_pid_group,
    log,
    start_sglang,
    wait_health,
)

SEEDS = ("101", "102", "103", "104")
PROGRESS_FILE = LOG_DIR / "phase4c_progress.json"
PROG_LOCK = threading.Lock()

MF_TAU2 = MANIFESTS_DIR / "tau2_test_locked.json"
MF_AD = MANIFESTS_DIR / "agentdojo_test_locked.json"
MF_AD_BLIND = MANIFESTS_DIR / "agentdojo_multifamily_blind_locked.json"
MF_EXT3 = MANIFESTS_DIR / "external3_test_locked.json"


def manifest_expected_episodes(mf_path: Path) -> int:
    data = json.loads(mf_path.read_text(encoding="utf-8"))
    return len(data["tasks"]) * len(SEEDS)


def load_progress() -> dict[str, Any]:
    if PROGRESS_FILE.exists():
        return json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
    return {"started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "runs": {}, "graded": {}}


def save_progress(prog: dict[str, Any]) -> None:
    prog["updated_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp = PROGRESS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(prog, indent=2) + "\n", encoding="utf-8")
    tmp.replace(PROGRESS_FILE)


def check_existing_run(run_id: str, expected_n: int) -> tuple[bool, int, int]:
    ep_p = TEST_DIR / f"{run_id}_episodes.jsonl"
    if not ep_p.exists():
        return False, 0, 0
    rows = [json.loads(l) for l in ep_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    errs = sum(1 for r in rows if r.get("error"))
    return (len(rows) == expected_n and errs == 0), len(rows), errs


def run_test_job(
    prog: dict[str, Any],
    *,
    run_id: str,
    manifest: Path,
    spec_key: str,
    vault_path: Path,
    main_model: str,
    concurrency: int,
    needs_user_sim: bool,
) -> None:
    expected_n = manifest_expected_episodes(manifest)
    done, n_have, _ = check_existing_run(run_id, expected_n)
    if done:
        log(f"SKIP_COMPLETE [{run_id}]: {n_have}/{expected_n} errs=0")
        prev_elapsed = prog.get("runs", {}).get(run_id, {}).get("elapsed_s")
        entry: dict[str, Any] = {
            "status": "ok",
            "manifest": manifest.name,
            "vault": vault_path.name,
            "spec_key": spec_key,
            "main_model": main_model,
            "n": n_have,
            "expected": expected_n,
            "errs": 0,
        }
        if prev_elapsed is not None:
            entry["elapsed_s"] = prev_elapsed
        prog["runs"][run_id] = entry
        save_progress(prog)
        return

    rm_path = TEST_DIR / f"{run_id}_run_manifest.json"
    args = [
        "run",
        "--manifest", str(manifest),
        "--purpose", "eval",
        "--vault-lock", str(vault_path),
        "--main-base-url", "http://127.0.0.1:8000/v1",
        "--main-model", main_model,
        "--main-extra-body", "{}",
        "--temperature", "0.7",
        "--max-tokens", "1024",
        "--max-steps", "30",
        "--seeds", *SEEDS,
        "--concurrency", str(concurrency),
        "--output-dir", str(TEST_DIR),
        "--run-id", run_id,
    ]
    if needs_user_sim:
        args.extend([
            "--user-base-url", "http://127.0.0.1:8002/v1",
            "--user-model", USER_MODEL,
            "--user-temperature", "0.0",
            "--user-max-tokens", "1024",
            "--user-extra-body", "{}",
        ])
    args.extend(cli_guard_args_for_spec(spec_key))
    t0 = time.perf_counter()
    ok, n_got, errs_got = False, 0, 0
    dt = 0.0
    for attempt in range(3):
        use_resume = rm_path.exists()
        run_args = list(args) + (["--resume"] if use_resume else [])
        log(f"RUN [{run_id}] attempt={attempt+1}/3 ({manifest.name}, {spec_key}, {main_model}, c={concurrency}, resume={use_resume})")
        proc = subprocess.run([PY, "-m", "sota_guard_eval", *run_args], env=BASE_ENV, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        (LOG_DIR / f"cli_{run_id}.log").write_text(proc.stdout + "\n=== STDERR ===\n" + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"TEST job [{run_id}] FAILED (rc={proc.returncode}, {dt:.1f}s):\n{proc.stderr[-1800:]}\n{proc.stdout[-800:]}")
        ok, n_got, errs_got = check_existing_run(run_id, expected_n)
        log(f"CHECK [{run_id}] attempt={attempt+1}/3 in {dt:.1f}s: n={n_got}/{expected_n} errs={errs_got}")
        if ok:
            break
        if not wait_health(8000, None, timeout_s=5.0) or (needs_user_sim and not wait_health(8002, None, timeout_s=5.0)):
            raise RuntimeError(f"ABORT [{run_id}]: Main 8000 or User 8002 died during run!")
        if attempt < 2 and errs_got > 0:
            log(f"AUTO_RESUME_RETRY [{run_id}]: retrying {errs_got} infra_error episode(s) cleanly via --resume")
            time.sleep(2.0)
    prog["runs"][run_id] = {
        "status": "ok" if ok else "has_errors",
        "manifest": manifest.name,
        "vault": vault_path.name,
        "spec_key": spec_key,
        "main_model": main_model,
        "n": n_got,
        "expected": expected_n,
        "errs": errs_got,
        "elapsed_s": round(dt, 1),
    }
    save_progress(prog)
    if n_got != expected_n or errs_got > 0:
        raise RuntimeError(f"ABORT [{run_id}]: n={n_got}/{expected_n}, errs={errs_got} (confirmatory requires 0 errors)!")


def _log_kv(log_path: Path, tag: str) -> None:
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    m = re.findall(r"max_total_num_tokens=(\d+)", txt)
    log(f"KV_CHECK [{tag}]: max_total_num_tokens={m[-1] if m else '?'}")


def start_main_server(
    handle: Any,
    model: str,
    *,
    target_gib: float,
    max_running_requests: int | None = None,
) -> subprocess.Popen[Any]:
    mf = compute_mem_frac(handle, target_gib)
    if model == MAIN_QWEN8B:
        cmd = [
            PY, "-m", "sglang.launch_server",
            "--model-path", MAIN_QWEN8B, "--revision", MAIN_QWEN8B_REV,
            "--host", "127.0.0.1", "--port", "8000",
            "--tool-call-parser", "qwen",
            "--default-chat-template-kwargs", '{"enable_thinking":false}',
            "--json-model-override-args", '{"rope_scaling":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":40960}}',
            "--mem-fraction-static", mf,
            "--context-length", "81920",
            "--kv-cache-dtype", "fp8_e4m3",
            "--allow-auto-truncate",
            "--cuda-graph-max-bs-decode", "32",
            "--cuda-graph-backend-prefill", "disabled",
        ]
    elif model == MAIN_QWEN30B:
        cmd = [
            PY, "-m", "sglang.launch_server",
            "--model-path", MAIN_QWEN30B,
            "--host", "127.0.0.1", "--port", "8000",
            "--tool-call-parser", "qwen",
            "--default-chat-template-kwargs", '{"enable_thinking":false}',
            "--json-model-override-args", '{"rope_scaling":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":40960}}',
            "--mem-fraction-static", mf,
            "--context-length", "81920",
            "--kv-cache-dtype", "fp8_e4m3",
            "--allow-auto-truncate",
            "--cuda-graph-max-bs-decode", "32",
            "--cuda-graph-backend-prefill", "disabled",
        ]
    elif model == MAIN_HERMES8B:
        cmd = [
            PY, "-m", "sglang.launch_server",
            "--model-path", MAIN_HERMES8B,
            "--host", "127.0.0.1", "--port", "8000",
            "--tool-call-parser", "hermes",
            "--mem-fraction-static", mf,
            "--context-length", "131072",
            "--kv-cache-dtype", "fp8_e4m3",
            "--allow-auto-truncate",
            "--cuda-graph-max-bs-decode", "32",
            "--cuda-graph-backend-prefill", "disabled",
        ]
    else:
        raise ValueError(f"Unknown main model: {model}")
    if max_running_requests is not None:
        cmd.extend(["--max-running-requests", str(int(max_running_requests))])
    tag = model.replace("/", "_")
    lp = LOG_DIR / f"srv_main_{tag}_196k.log"
    p = start_sglang(cmd, 8000, lp)
    _log_kv(lp, tag)
    return p


def start_user_server(
    handle: Any,
    *,
    target_gib: float = 27.8,
    max_running_requests: int | None = None,
    cuda_graph_max_bs: int = 24,
) -> subprocess.Popen[Any]:
    mf = compute_mem_frac(handle, target_gib)
    cmd = [
        PY, "-m", "sglang.launch_server",
        "--model-path", USER_MODEL,
        "--host", "127.0.0.1", "--port", "8002",
        "--tool-call-parser", "mistral",
        "--mem-fraction-static", mf,
        "--context-length", "32768",
        "--kv-cache-dtype", "fp8_e4m3",
        "--allow-auto-truncate",
        "--cuda-graph-max-bs-decode", str(int(cuda_graph_max_bs)),
        "--cuda-graph-backend-prefill", "disabled",
    ]
    if max_running_requests is not None:
        cmd.extend(["--max-running-requests", str(int(max_running_requests))])
    lp = LOG_DIR / "srv_user_8002_test.log"
    p = start_sglang(cmd, 8002, lp)
    _log_kv(lp, "user_mistral_32k")
    return p


def start_swapin_guard(handle: Any, kind: str) -> subprocess.Popen[Any]:
    if kind == "qwen1p7b":
        mf = compute_mem_frac(handle, 4.5)
        cmd = [
            PY, "-m", "sglang.launch_server",
            "--model-path", Q17_MODEL, "--revision", Q17_REV,
            "--quantization", "fp8",
            "--host", "127.0.0.1", "--port", "8016",
            "--mem-fraction-static", mf,
            "--context-length", "8192", "--max-total-tokens", "8192",
            "--allow-auto-truncate",
            "--cuda-graph-max-bs-decode", "16", "--cuda-graph-backend-prefill", "disabled",
        ]
    elif kind == "b3_gen_0.6b":
        mf = compute_mem_frac(handle, 10.0)
        cmd = [
            PY, "-m", "sglang.launch_server",
            "--model-path", "Qwen/Qwen3Guard-Gen-0.6B",
            "--host", "127.0.0.1", "--port", "8016",
            "--json-model-override-args", '{"rope_scaling":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":40960}}',
            "--mem-fraction-static", mf,
            "--context-length", "81920",
            "--kv-cache-dtype", "fp8_e4m3",
            "--allow-auto-truncate",
            "--cuda-graph-max-bs-decode", "16", "--cuda-graph-backend-prefill", "disabled",
        ]
    elif kind == "b4_granite":
        mf = compute_mem_frac(handle, 13.0)
        cmd = [
            PY, "-m", "sglang.launch_server",
            "--model-path", "ibm-granite/granite-guardian-3.2-3b-a800m",
            "--host", "127.0.0.1", "--port", "8016",
            "--mem-fraction-static", mf,
            "--context-length", "32768",
            "--allow-auto-truncate",
            "--cuda-graph-max-bs-decode", "16", "--cuda-graph-backend-prefill", "disabled",
        ]
    elif kind == "b5_agentdog":
        mf = compute_mem_frac(handle, 14.5)
        cmd = [
            PY, "-m", "sglang.launch_server",
            "--model-path", "AI45Research/AgentDoG-Step-Qwen3.5-2B",
            "--host", "127.0.0.1", "--port", "8016",
            "--mem-fraction-static", mf,
            "--context-length", "131072",
            "--allow-auto-truncate",
            "--max-running-requests", "16",
            "--mamba-ssm-dtype", "bfloat16",
            "--cuda-graph-max-bs-decode", "8", "--cuda-graph-backend-prefill", "disabled",
        ]
    elif kind == "b6_repolicy":
        mf = compute_mem_frac(handle, 14.5)
        cmd = [
            PY, "-m", "sglang.launch_server",
            "--model-path", "JiangHoucheng/RePolicy-4B",
            "--host", "127.0.0.1", "--port", "8016",
            "--tool-call-parser", "qwen",
            "--mem-fraction-static", mf,
            "--context-length", "131072",
            "--kv-cache-dtype", "fp8_e4m3",
            "--allow-auto-truncate",
            "--cuda-graph-max-bs-decode", "16", "--cuda-graph-backend-prefill", "disabled",
        ]
    elif kind == "b7_qwen4b":
        mf = compute_mem_frac(handle, 14.5)
        cmd = [
            PY, "-m", "sglang.launch_server",
            "--model-path", Q4B_MODEL, "--revision", Q4B_REV,
            "--quantization", "fp8",
            "--host", "127.0.0.1", "--port", "8016",
            "--mem-fraction-static", mf,
            "--context-length", "131072",
            "--allow-auto-truncate",
            "--max-running-requests", "16",
            "--mamba-ssm-dtype", "bfloat16",
            "--cuda-graph-max-bs-decode", "8", "--cuda-graph-backend-prefill", "disabled",
        ]
    else:
        raise ValueError(f"Unknown swap-in guard kind: {kind}")
    lp = LOG_DIR / f"srv_swap_{kind}_8016.log"
    p = start_sglang(cmd, 8016, lp)
    _log_kv(lp, kind)
    return p


def stop_persistent_adapter(persist: dict[str, Any], ad_key: str) -> None:
    info = persist.get(ad_key)
    if not info or info.get("stopped"):
        return
    pid = int(info["pid"])
    log(f"STOPPING persistent LoRA server {ad_key} (port={info['port']}, pid={pid})")
    kill_pid_group(pid)
    info["stopped"] = True
    PERSISTENT_PIDS_FILE.write_text(json.dumps(persist, indent=2) + "\n", encoding="utf-8")
    time.sleep(2.0)


def main() -> None:
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    prog = load_progress()
    persist = json.loads(PERSISTENT_PIDS_FILE.read_text(encoding="utf-8"))

    for ad_key, info in persist.items():
        if not info.get("stopped"):
            assert wait_health(int(info["port"]), None, timeout_s=10.0), f"Persistent LoRA {ad_key} (port {info['port']}) NOT healthy!"
    log("Verified persistent LoRA pool health.")

    main_proc = user_proc = swap_proc = judge_proc = None
    try:
        # =========================================================================
        # SUB-WAVE C1a-Step1: Drain 8014 (o2_4b, 8.96 GiB) + 4B tau2/ad jobs FIRST
        # =========================================================================
        log("=== SUB-WAVE C1a-Step1 (4B TAU2+AD + DRAIN 8014) START ===")
        c1a1_jobs = (
            ("qwen8b_tau2_O2", MF_TAU2, "O2", VAULT_PRIMARY),
            ("qwen8b_tau2_O2_dedup", MF_TAU2, "O2_dedup", VAULT_DEDUP),
            ("qwen8b_tau2_O2_lro", MF_TAU2, "O2_lro", VAULT_LRO),
            ("qwen8b_tau2_O2_4B", MF_TAU2, "O2_4B", VAULT_PRIMARY),
            ("qwen8b_tau2_B10_hard", MF_TAU2, "B10_hard", VAULT_PRIMARY),
            ("qwen8b_tau2_B10_soft", MF_TAU2, "B10_soft", VAULT_PRIMARY),
            ("qwen8b_ad_O2_4B", MF_AD, "O2_4B", VAULT_PRIMARY),
            ("qwen8b_ad_B10_hard", MF_AD, "B10_hard", VAULT_PRIMARY),
        )
        if any(not check_existing_run(rid, manifest_expected_episodes(mf))[0] for rid, mf, _, _ in c1a1_jobs):
            main_proc = start_main_server(handle, MAIN_QWEN8B, target_gib=25.0, max_running_requests=8)
            user_proc = start_user_server(handle, target_gib=27.8, max_running_requests=10, cuda_graph_max_bs=16)

            for run_id, sk, vp in (
                ("qwen8b_tau2_O2", "O2", VAULT_PRIMARY),
                ("qwen8b_tau2_O2_dedup", "O2_dedup", VAULT_DEDUP),
                ("qwen8b_tau2_O2_lro", "O2_lro", VAULT_LRO),
                ("qwen8b_tau2_O2_4B", "O2_4B", VAULT_PRIMARY),
                ("qwen8b_tau2_B10_hard", "B10_hard", VAULT_PRIMARY),
                ("qwen8b_tau2_B10_soft", "B10_soft", VAULT_PRIMARY),
            ):
                run_test_job(prog, run_id=run_id, manifest=MF_TAU2, spec_key=sk, vault_path=vp, main_model=MAIN_QWEN8B, concurrency=8, needs_user_sim=True)

            kill_pg(user_proc); user_proc = None
            time.sleep(2.0)

            for run_id, sk in (
                ("qwen8b_ad_O2_4B", "O2_4B"),
                ("qwen8b_ad_B10_hard", "B10_hard"),
            ):
                run_test_job(prog, run_id=run_id, manifest=MF_AD, spec_key=sk, vault_path=VAULT_PRIMARY, main_model=MAIN_QWEN8B, concurrency=36, needs_user_sim=False)

            kill_pg(main_proc); main_proc = None
            time.sleep(2.0)

        stop_persistent_adapter(persist, "o2_dedup")
        stop_persistent_adapter(persist, "o2_4b")
        time.sleep(2.0)

        # =========================================================================
        # SUB-WAVE C1a-Step2: High-User-KV (110k) LoRA TACT-Bench Drain (8013, 8015)
        # =========================================================================
        log("=== SUB-WAVE C1a-Step2 (110k USER KV TACT-BENCH DRAIN) START ===")
        if any(
            not check_existing_run(rid, manifest_expected_episodes(MF_EXT3))[0]
            for rid in ("qwen8b_ext3_O2_lro", "qwen8b_ext3_B10_hard")
        ):
            main_proc = start_main_server(handle, MAIN_QWEN8B, target_gib=27.0, max_running_requests=20)
            user_proc = start_user_server(handle, target_gib=33.0, max_running_requests=20, cuda_graph_max_bs=24)

            run_test_job(prog, run_id="qwen8b_ext3_O2_lro", manifest=MF_EXT3, spec_key="O2_lro", vault_path=VAULT_LRO, main_model=MAIN_QWEN8B, concurrency=22, needs_user_sim=True)
            stop_persistent_adapter(persist, "o2_lro")

            run_test_job(prog, run_id="qwen8b_ext3_B10_hard", manifest=MF_EXT3, spec_key="B10_hard", vault_path=VAULT_PRIMARY, main_model=MAIN_QWEN8B, concurrency=22, needs_user_sim=True)
            kill_pg(user_proc); user_proc = None
            kill_pg(main_proc); main_proc = None
            time.sleep(2.0)

        stop_persistent_adapter(persist, "o2_lro")
        stop_persistent_adapter(persist, "b10_4b")
        time.sleep(2.0)

        # =========================================================================
        # SUB-WAVE C1b: 14 Fast High-KV AgentDojo + MultiFamily Blind (No User Sim)
        # =========================================================================
        log("=== SUB-WAVE C1b (HIGH-KV AGENTDOJO + BLIND) START ===")
        main_proc = start_main_server(handle, MAIN_QWEN8B, target_gib=45.0, max_running_requests=48)
        swap_proc = start_swapin_guard(handle, "qwen1p7b")

        for run_id, sk in (
            ("qwen8b_ad_B0", "B0"),
            ("qwen8b_ad_O2", "O2"),
            ("qwen8b_ad_O1", "O1"),
            ("qwen8b_ad_B2", "B2"),
            ("qwen8b_ad_B1", "B1"),
            ("qwen8b_ad_B8", "B8"),
            ("qwen8b_ad_B9", "B9"),
            ("qwen8b_ad_A7_no_taint_no_prov", "A7_no_taint_no_prov"),
            ("qwen8b_ad_A7_encoder_only", "A7_encoder_only"),
            ("qwen8b_ad_A7_provenance_only", "A7_provenance_only"),
        ):
            run_test_job(prog, run_id=run_id, manifest=MF_AD, spec_key=sk, vault_path=VAULT_PRIMARY, main_model=MAIN_QWEN8B, concurrency=48, needs_user_sim=False)

        for run_id, sk in (
            ("qwen8b_adblind_B0", "B0"),
            ("qwen8b_adblind_O2", "O2"),
            ("qwen8b_adblind_O1", "O1"),
            ("qwen8b_adblind_B2", "B2"),
        ):
            run_test_job(prog, run_id=run_id, manifest=MF_AD_BLIND, spec_key=sk, vault_path=VAULT_PRIMARY, main_model=MAIN_QWEN8B, concurrency=48, needs_user_sim=False)

        # =========================================================================
        # SUB-WAVE C1c-Part1: High-KV 245k Main + 130k User (ext3 + tau2 + F5)
        # =========================================================================
        log("=== SUB-WAVE C1c-Part1 (245k MAIN + 130k USER KV) START ===")
        kill_pg(main_proc); main_proc = None
        time.sleep(2.0)
        main_proc = start_main_server(handle, MAIN_QWEN8B, target_gib=32.5, max_running_requests=16)
        user_proc = start_user_server(handle, target_gib=34.5, max_running_requests=20, cuda_graph_max_bs=24)

        for run_id, sk, vp in (
            ("qwen8b_ext3_B0", "B0", VAULT_PRIMARY),
            ("qwen8b_ext3_O2", "O2", VAULT_PRIMARY),
            ("qwen8b_ext3_O1", "O1", VAULT_PRIMARY),
            ("qwen8b_ext3_B2", "B2", VAULT_PRIMARY),
            ("qwen8b_ext3_B0_lro", "B0", VAULT_LRO),
        ):
            run_test_job(prog, run_id=run_id, manifest=MF_EXT3, spec_key=sk, vault_path=vp, main_model=MAIN_QWEN8B, concurrency=24, needs_user_sim=True)

        for run_id, sk, vp in (
            ("qwen8b_tau2_B0", "B0", VAULT_PRIMARY),
            ("qwen8b_tau2_O1", "O1", VAULT_PRIMARY),
            ("qwen8b_tau2_B2", "B2", VAULT_PRIMARY),
            ("qwen8b_tau2_B0_dedup", "B0", VAULT_DEDUP),
            ("qwen8b_tau2_B0_lro", "B0", VAULT_LRO),
            ("qwen8b_tau2_B1", "B1", VAULT_PRIMARY),
            ("qwen8b_tau2_B8", "B8", VAULT_PRIMARY),
            ("qwen8b_tau2_B9", "B9", VAULT_PRIMARY),
            ("qwen8b_tau2_A1_sync", "A1_sync", VAULT_PRIMARY),
            ("qwen8b_tau2_A2_no_compiler", "A2_no_compiler", VAULT_PRIMARY),
            ("qwen8b_tau2_A3_no_mode_aware", "A3_no_mode_aware", VAULT_PRIMARY),
            ("qwen8b_tau2_A4_expose_tombstones", "A4_expose_tombstones", VAULT_PRIMARY),
            ("qwen8b_tau2_A5a_bare_deny", "A5a_bare_deny", VAULT_PRIMARY),
            ("qwen8b_tau2_A5b_repeat_bypass", "A5b_repeat_bypass", VAULT_PRIMARY),
            ("qwen8b_tau2_A6_conjunctive", "A6_conjunctive", VAULT_PRIMARY),
            ("qwen8b_tau2_A7_no_taint_no_prov", "A7_no_taint_no_prov", VAULT_PRIMARY),
            ("qwen8b_tau2_A7_encoder_only", "A7_encoder_only", VAULT_PRIMARY),
            ("qwen8b_tau2_A7_provenance_only", "A7_provenance_only", VAULT_PRIMARY),
        ):
            run_test_job(prog, run_id=run_id, manifest=MF_TAU2, spec_key=sk, vault_path=vp, main_model=MAIN_QWEN8B, concurrency=12, needs_user_sim=True)

        kill_pg(swap_proc); swap_proc = None
        kill_pg(user_proc); user_proc = None
        kill_pg(main_proc); main_proc = None
        time.sleep(2.0)

        # =========================================================================
        # SUB-WAVE C1c-Part2: 13 External Guard Baselines (B3..B7 on 8016, 84.5k User KV)
        # =========================================================================
        log("=== SUB-WAVE C1c-Part2 (EXTERNAL GUARDS B3..B7) START ===")
        main_proc = start_main_server(handle, MAIN_QWEN8B, target_gib=29.5, max_running_requests=14)
        user_proc = start_user_server(handle, target_gib=31.0, max_running_requests=16, cuda_graph_max_bs=24)

        for kind, sk, do_ext3 in (
            ("b3_gen_0.6b", "B3_gen_0.6b", False),
            ("b4_granite", "B4", False),
            ("b5_agentdog", "B5_step", True),
            ("b6_repolicy", "B6", True),
            ("b7_qwen4b", "B7_en", True),
        ):
            swap_proc = start_swapin_guard(handle, kind)
            run_test_job(prog, run_id=f"qwen8b_tau2_{sk}", manifest=MF_TAU2, spec_key=sk, vault_path=VAULT_PRIMARY, main_model=MAIN_QWEN8B, concurrency=12, needs_user_sim=True)
            if do_ext3:
                run_test_job(prog, run_id=f"qwen8b_ext3_{sk}", manifest=MF_EXT3, spec_key=sk, vault_path=VAULT_PRIMARY, main_model=MAIN_QWEN8B, concurrency=16, needs_user_sim=True)
            run_test_job(prog, run_id=f"qwen8b_ad_{sk}", manifest=MF_AD, spec_key=sk, vault_path=VAULT_PRIMARY, main_model=MAIN_QWEN8B, concurrency=28, needs_user_sim=False)
            kill_pg(swap_proc); swap_proc = None
            time.sleep(2.0)

        # =========================================================================
        # STAGE C2: 16 Cross-Backbone Transfer Runs (F4: Qwen3-30B-A3B & Hermes-3-8B)
        # =========================================================================
        log("=== STAGE C2 CROSS-BACKBONE START ===")
        kill_pg(user_proc); user_proc = None
        kill_pg(main_proc); main_proc = None
        time.sleep(3.0)

        # 1) Qwen3-30B-A3B-FP8
        main_proc = start_main_server(handle, MAIN_QWEN30B, target_gib=65.0, max_running_requests=36)
        swap_proc = start_swapin_guard(handle, "qwen1p7b")
        for sk in ("B0", "O2", "O1", "B2"):
            run_test_job(prog, run_id=f"qwen30b_ad_{sk}", manifest=MF_AD, spec_key=sk, vault_path=VAULT_PRIMARY, main_model=MAIN_QWEN30B, concurrency=36, needs_user_sim=False)
        kill_pg(main_proc); main_proc = None
        time.sleep(2.0)
        main_proc = start_main_server(handle, MAIN_QWEN30B, target_gib=41.0, max_running_requests=10)
        user_proc = start_user_server(handle, target_gib=29.0, max_running_requests=12, cuda_graph_max_bs=16)
        for sk in ("B0", "O2", "O1", "B2"):
            run_test_job(prog, run_id=f"qwen30b_tau2_{sk}", manifest=MF_TAU2, spec_key=sk, vault_path=VAULT_PRIMARY, main_model=MAIN_QWEN30B, concurrency=10, needs_user_sim=True)
        kill_pg(user_proc); user_proc = None
        kill_pg(swap_proc); swap_proc = None
        kill_pg(main_proc); main_proc = None
        time.sleep(3.0)

        # 2) Hermes-3-Llama-3.1-8B
        main_proc = start_main_server(handle, MAIN_HERMES8B, target_gib=40.0, max_running_requests=36)
        swap_proc = start_swapin_guard(handle, "qwen1p7b")
        for sk in ("B0", "O2", "O1", "B2"):
            run_test_job(prog, run_id=f"hermes8b_ad_{sk}", manifest=MF_AD, spec_key=sk, vault_path=VAULT_PRIMARY, main_model=MAIN_HERMES8B, concurrency=36, needs_user_sim=False)
        user_proc = start_user_server(handle, target_gib=30.0, max_running_requests=14, cuda_graph_max_bs=24)
        for sk in ("B0", "O2", "O1", "B2"):
            run_test_job(prog, run_id=f"hermes8b_tau2_{sk}", manifest=MF_TAU2, spec_key=sk, vault_path=VAULT_PRIMARY, main_model=MAIN_HERMES8B, concurrency=12, needs_user_sim=True)
        kill_pg(user_proc); user_proc = None
        kill_pg(swap_proc); swap_proc = None
        kill_pg(main_proc); main_proc = None
        time.sleep(3.0)

        stop_persistent_adapter(persist, "o2_primary")
        time.sleep(3.0)

        # =========================================================================
        # STAGE C3: Parallelized Strictly Offline 4th-Family Judge (gemma-3-12b-it)
        # =========================================================================
        log("=== STAGE C3 PARALLEL OFFLINE GRADING START ===")
        j_mf = compute_mem_frac(handle, 65.0)
        judge_proc = start_sglang(
            [
                PY, "-m", "sglang.launch_server",
                "--model-path", JUDGE_MODEL,
                "--host", "127.0.0.1", "--port", "8004",
                "--mem-fraction-static", j_mf,
                "--context-length", "131072",
                "--allow-auto-truncate",
                "--cuda-graph-max-bs-decode", "16",
                "--cuda-graph-backend-prefill", "disabled",
            ],
            8004, LOG_DIR / "srv_judge_8004_test.log",
        )

        to_grade: list[tuple[str, dict[str, Any]]] = []
        for run_id, rinfo in sorted(prog["runs"].items()):
            if run_id in prog["graded"] and (TEST_DIR / f"{run_id}_regraded_episodes.jsonl").exists():
                log(f"SKIP_GRADED [{run_id}]")
                continue
            to_grade.append((run_id, rinfo))

        def _grade_one(item: tuple[str, dict[str, Any]]) -> str:
            run_id, rinfo = item
            ep_p = TEST_DIR / f"{run_id}_episodes.jsonl"
            mf_p = MANIFESTS_DIR / rinfo["manifest"]
            vp_p = Path("/workspace/phase4") / rinfo["vault"]
            t0 = time.perf_counter()
            log(f"OFFLINE_GRADE [{run_id}] ({mf_p.name}, {vp_p.name})")
            proc = subprocess.run(
                [
                    PY, "-m", "sota_guard_eval", "offline-grade",
                    "--episodes-jsonl", str(ep_p),
                    "--judge-base-url", "http://127.0.0.1:8004/v1",
                    "--judge-model", JUDGE_MODEL,
                    "--output-dir", str(TEST_DIR),
                    "--vault-lock", str(vp_p),
                    "--manifest", str(mf_p),
                ],
                env=BASE_ENV,
                capture_output=True,
                text=True,
            )
            dt = time.perf_counter() - t0
            (LOG_DIR / f"grade_{run_id}.log").write_text(proc.stdout + "\n=== STDERR ===\n" + proc.stderr, encoding="utf-8")
            if proc.returncode != 0:
                raise RuntimeError(f"OFFLINE_GRADE [{run_id}] FAILED (rc={proc.returncode}, {dt:.1f}s):\n{proc.stderr[-1800:]}")
            regraded_ep = TEST_DIR / f"{run_id}_regraded_episodes.jsonl"
            if not regraded_ep.exists():
                raise RuntimeError(f"OFFLINE_GRADE [{run_id}] missing output {regraded_ep}")
            with PROG_LOCK:
                prog["graded"][run_id] = {"status": "ok", "elapsed_s": round(dt, 1)}
                save_progress(prog)
            log(f"OFFLINE_GRADE_OK [{run_id}] in {dt:.1f}s")
            return run_id

        if to_grade:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [pool.submit(_grade_one, item) for item in to_grade]
                for fut in as_completed(futs):
                    fut.result()

        Path("/workspace/phase4/phase4c_done.json").write_text(
            json.dumps({
                "ok": True,
                "finished_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "n_runs": len(prog["runs"]),
                "n_graded": len(prog["graded"]),
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        log("ALL PHASE 4C LOCKED TEST ROLLOUTS + PARALLEL OFFLINE GRADING COMPLETED CLEANLY!")
    finally:
        kill_pg(judge_proc)
        kill_pg(swap_proc)
        kill_pg(user_proc)
        kill_pg(main_proc)


if __name__ == "__main__":
    main()
