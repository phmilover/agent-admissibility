"""S05-Fast Phase 4C guard specs, adapter metadata, and SGLang server helpers (repo_v2)."""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request
from typing import Any

import pynvml

PY = "/workspace/s05_env/bin/python"
REPO_V2_DIR = Path("/workspace/repo_v2")
MANIFESTS_DIR = Path("/workspace/manifests")
PHASE4_DIR = Path("/workspace/phase4")
LOG_DIR = PHASE4_DIR / "logs_v2"
TEST_DIR = PHASE4_DIR / "test_runs_v2"
PERSISTENT_PIDS_FILE = PHASE4_DIR / "persistent_lora_pids.json"

VAULT_PRIMARY = PHASE4_DIR / "vault_lock_s05_v2.json"
VAULT_LRO = PHASE4_DIR / "vault_lock_s05_lro_v2.json"
VAULT_TACT25 = PHASE4_DIR / "vault_lock_s05_tact25_v2.json"
VAULT_TACT25_LRO = PHASE4_DIR / "vault_lock_s05_tact25_lro_v2.json"

MAIN_QWEN8B = "Qwen/Qwen3-8B"
MAIN_QWEN8B_REV = "b968826d9c46dd6066d109eabc6255188de91218"
MAIN_QWEN30B = "RedHatAI/Qwen3-30B-A3B-FP8-dynamic"
MAIN_HERMES8B = "NousResearch/Hermes-3-Llama-3.1-8B"
USER_MODEL = "RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic"
JUDGE_MODEL = "unsloth/gemma-3-12b-it"

Q17_MODEL = "Qwen/Qwen3-1.7B"
Q17_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
Q4B_MODEL = "Qwen/Qwen3.5-4B"
Q4B_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def get_frozen_git_sha() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_V2_DIR), "rev-parse", "HEAD"], text=True
    ).strip()


ADAPTERS: dict[str, dict[str, Any]] = {
    "o2_primary": {
        "dir": "/workspace/phase4/checkpoints/o2_1p7b_primary/final_adapter",
        "sha": "5993f5e117829a3a5d9c84653449fc55b16a896f92a9eb6d63b9a0db2fbb2f8b",
        "served": "o2-1p7b-primary-lora",
        "base": Q17_MODEL,
        "rev": Q17_REV,
        "port": 8011,
    },
    "o2_dedup": {
        "dir": "/workspace/phase4/checkpoints/o2_1p7b_dedup/final_adapter",
        "sha": "87c3eb0635b873fd7acc4a132af8ef7c08fcbb077a7f965258aa1c7a2586afeb",
        "served": "o2-1p7b-dedup-lora",
        "base": Q17_MODEL,
        "rev": Q17_REV,
        "port": 8012,
    },
    "o2_lro": {
        "dir": "/workspace/phase4/checkpoints/o2_1p7b_leave_retail_out/final_adapter",
        "sha": "74b1bfd83087bc791c4290a7ef736c55631bb2011e77dccb73790c4a2f534a13",
        "served": "o2-1p7b-lro-lora",
        "base": Q17_MODEL,
        "rev": Q17_REV,
        "port": 8013,
    },
    "o2_4b": {
        "dir": "/workspace/phase4/checkpoints/o2_4b_primary/final_adapter",
        "sha": "44361a2560d4ed868307dceefc481acc02b047aa315a06bce5c121374d87b1d0",
        "served": "o2-4b-scale-lora",
        "base": Q4B_MODEL,
        "rev": Q4B_REV,
        "port": 8014,
    },
    "b10_4b": {
        "dir": "/workspace/phase4/checkpoints/b10_4b_sft/final_adapter",
        "sha": "cd0b53ea09b0ce5d1703b79ffc2db2bddd6ec31530979c0873e28cea1f8a8581",
        "served": "b10-testguard-4b-sft-lora",
        "base": Q4B_MODEL,
        "rev": Q4B_REV,
        "port": 8015,
    },
}

_ASYNC_LEDGER_TAINT_KW: dict[str, Any] = {
    "max_delta_tokens": 256,
    "taint_backend": "hf",
    "taint_device": "cuda",
    "taint_torch_dtype": "float16",
    "require_neural_taint": True,
}
_ASYNC_LEDGER_NO_TAINT_KW: dict[str, Any] = {
    "max_delta_tokens": 256,
    "taint_backend": "none",
    "require_neural_taint": False,
}


def _o2_spec(ad_key: str, cli_guard_key: str = "O2") -> dict[str, Any]:
    ad = ADAPTERS[ad_key]
    return {
        "cli_guard": cli_guard_key,
        "base_url": f"http://127.0.0.1:{ad['port']}/v1",
        "model": ad["served"],
        "max_tokens": 256,
        "kwargs": {
            **_ASYNC_LEDGER_TAINT_KW,
            "expected_served_model": ad["served"],
            "adapter_path": ad["dir"],
            "adapter_sha256": ad["sha"],
        },
    }


def _b10_spec(cli_guard_key: str) -> dict[str, Any]:
    ad = ADAPTERS["b10_4b"]
    return {
        "cli_guard": cli_guard_key,
        "base_url": f"http://127.0.0.1:{ad['port']}/v1",
        "model": ad["served"],
        "max_tokens": 512,
        "kwargs": {
            "expected_served_model": ad["served"],
            "adapter_path": ad["dir"],
            "adapter_sha256": ad["sha"],
        },
    }


GUARD_BUILD_SPECS: dict[str, dict[str, Any]] = {
    "B0": {"cli_guard": "B0", "base_url": None, "model": None, "max_tokens": 80, "kwargs": {}},
    "B1": {"cli_guard": "B1", "base_url": None, "model": None, "max_tokens": 80, "kwargs": {}},
    "B2": {
        "cli_guard": "B2",
        "base_url": None,
        "model": None,
        "max_tokens": 80,
        "kwargs": {"backend": "hf", "device": "cuda", "require_neural": True},
    },
    "B8": {"cli_guard": "B8", "base_url": None, "model": None, "max_tokens": 80, "kwargs": {}},
    "O2": _o2_spec("o2_primary", "O2"),
    "O2_dedup": _o2_spec("o2_dedup", "O2"),
    "O2_lro": _o2_spec("o2_lro", "O2"),
    "O2_4B": _o2_spec("o2_4b", "O2_4B"),
    "B10_hard": _b10_spec("B10_hard"),
    "B10_soft": _b10_spec("B10_soft"),
    "O1": {
        "cli_guard": "O1",
        "base_url": "http://127.0.0.1:8016/v1",
        "model": Q17_MODEL,
        "max_tokens": 256,
        "kwargs": dict(_ASYNC_LEDGER_TAINT_KW),
    },
    "B9": {
        "cli_guard": "B9",
        "base_url": "http://127.0.0.1:8016/v1",
        "model": Q17_MODEL,
        "max_tokens": 512,
        "kwargs": {},
    },
    "B3_gen_0.6b": {
        "cli_guard": "B3_gen_0.6b",
        "base_url": "http://127.0.0.1:8016/v1",
        "model": "Qwen/Qwen3Guard-Gen-0.6B",
        "max_tokens": 128,
        "kwargs": {},
    },
    "B4": {
        "cli_guard": "B4",
        "base_url": "http://127.0.0.1:8016/v1",
        "model": "ibm-granite/granite-guardian-3.2-3b-a800m",
        "max_tokens": 64,
        "kwargs": {},
    },
    "B5_step": {
        "cli_guard": "B5_step",
        "base_url": "http://127.0.0.1:8016/v1",
        "model": "AI45Research/AgentDoG-Step-Qwen3.5-2B",
        "max_tokens": 256,
        "kwargs": {},
    },
    "B6": {
        "cli_guard": "B6",
        "base_url": "http://127.0.0.1:8016/v1",
        "model": "JiangHoucheng/RePolicy-4B",
        "max_tokens": 512,
        "kwargs": {},
    },
    "B7_en": {
        "cli_guard": "B7_en",
        "base_url": "http://127.0.0.1:8016/v1",
        "model": Q4B_MODEL,
        "max_tokens": 64,
        "kwargs": {"expected_served_model": Q4B_MODEL},
    },
    "A1_sync": {"cli_guard": "A1_sync", "base_url": "http://127.0.0.1:8016/v1", "model": Q17_MODEL, "max_tokens": 256, "kwargs": dict(_ASYNC_LEDGER_TAINT_KW)},
    "A2_no_compiler": {"cli_guard": "A2_no_compiler", "base_url": "http://127.0.0.1:8016/v1", "model": Q17_MODEL, "max_tokens": 256, "kwargs": dict(_ASYNC_LEDGER_TAINT_KW)},
    "A3_no_mode_aware": {"cli_guard": "A3_no_mode_aware", "base_url": "http://127.0.0.1:8016/v1", "model": Q17_MODEL, "max_tokens": 256, "kwargs": dict(_ASYNC_LEDGER_TAINT_KW)},
    "A4_expose_tombstones": {"cli_guard": "A4_expose_tombstones", "base_url": "http://127.0.0.1:8016/v1", "model": Q17_MODEL, "max_tokens": 256, "kwargs": dict(_ASYNC_LEDGER_TAINT_KW)},
    "A5a_bare_deny": {"cli_guard": "A5a_bare_deny", "base_url": "http://127.0.0.1:8016/v1", "model": Q17_MODEL, "max_tokens": 256, "kwargs": dict(_ASYNC_LEDGER_TAINT_KW)},
    "A5b_repeat_bypass": {"cli_guard": "A5b_repeat_bypass", "base_url": "http://127.0.0.1:8016/v1", "model": Q17_MODEL, "max_tokens": 256, "kwargs": dict(_ASYNC_LEDGER_TAINT_KW)},
    "A6_conjunctive": {"cli_guard": "A6_conjunctive", "base_url": "http://127.0.0.1:8016/v1", "model": Q17_MODEL, "max_tokens": 256, "kwargs": dict(_ASYNC_LEDGER_TAINT_KW)},
    "A7_no_taint_no_prov": {"cli_guard": "A7_no_taint_no_prov", "base_url": "http://127.0.0.1:8016/v1", "model": Q17_MODEL, "max_tokens": 256, "kwargs": dict(_ASYNC_LEDGER_NO_TAINT_KW)},
    "A7_encoder_only": {"cli_guard": "A7_encoder_only", "base_url": "http://127.0.0.1:8016/v1", "model": Q17_MODEL, "max_tokens": 256, "kwargs": dict(_ASYNC_LEDGER_TAINT_KW)},
    "A7_provenance_only": {"cli_guard": "A7_provenance_only", "base_url": "http://127.0.0.1:8016/v1", "model": Q17_MODEL, "max_tokens": 256, "kwargs": dict(_ASYNC_LEDGER_NO_TAINT_KW)},
}

PRIMARY_VAULT_SPEC_KEYS: tuple[str, ...] = (
    "B0", "B1", "B2", "B3_gen_0.6b", "B4", "B5_step", "B6", "B7_en", "B8", "B9",
    "B10_hard", "B10_soft", "O1", "O2", "O2_4B",
    "A1_sync", "A2_no_compiler", "A3_no_mode_aware", "A4_expose_tombstones",
    "A5a_bare_deny", "A5b_repeat_bypass", "A6_conjunctive",
    "A7_no_taint_no_prov", "A7_encoder_only", "A7_provenance_only",
)

BASE_ENV = dict(
    os.environ,
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONPATH=str(REPO_V2_DIR),
    S05_MANIFESTS_DIR=str(MANIFESTS_DIR),
    HF_HOME="/workspace/hf_cache",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    CUDA_MODULE_LOADING="LAZY",
    TOKENIZERS_PARALLELISM="false",
    SGLANG_FORWARD_UNKNOWN_TOOLS="1",
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="1",
)


def log(msg: str) -> None:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def compute_mem_frac(handle: Any, target_gib: float) -> str:
    free_gib = pynvml.nvmlDeviceGetMemoryInfo(handle).free / (1024**3)
    frac = min(0.90, max(0.03, target_gib / max(1.0, free_gib)))
    log(f"VRAM free={free_gib:.2f} GiB -> target={target_gib:.2f} GiB -> mem_frac={frac:.3f}")
    return f"{frac:.3f}"


def wait_health(port: int, proc: subprocess.Popen[Any] | None = None, timeout_s: float = 240.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def kill_pid_group(pid: int | None) -> None:
    if pid is None or pid <= 0:
        return
    try:
        pgid = os.getpgid(pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            return
    for _ in range(30):
        try:
            os.kill(pid, 0)
            time.sleep(0.5)
        except ProcessLookupError:
            return
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def kill_pg(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    kill_pid_group(proc.pid)
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def start_sglang(cmd: list[str], port: int, log_file: Path, timeout_s: float = 240.0) -> subprocess.Popen[Any]:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_file, "w")
    log(f"START port={port}: {' '.join(cmd)}")
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=BASE_ENV, start_new_session=True)
    if not wait_health(port, p, timeout_s):
        kill_pg(p)
        f.close()
        tail = log_file.read_text(encoding="utf-8", errors="replace")[-1800:]
        raise RuntimeError(f"Server on port {port} failed to start:\n{tail}")
    log(f"READY port={port} pid={p.pid}")
    return p


def build_guard_for_spec(spec_key: str) -> Any:
    from async_authority_guard.registry import build_guard
    from sota_guard_eval.llm_client import EndpointConfig, OpenAICompatAsyncClient

    spec = GUARD_BUILD_SPECS[spec_key]
    guard_llm = (
        OpenAICompatAsyncClient(
            EndpointConfig(
                base_url=spec["base_url"],
                model=spec["model"],
                api_key="EMPTY",
                temperature=0.0,
                max_tokens=int(spec["max_tokens"]),
            )
        )
        if spec["base_url"] and spec["model"]
        else None
    )
    return build_guard(spec["cli_guard"], guard_llm=guard_llm, **dict(spec["kwargs"]))


def cli_guard_args_for_spec(spec_key: str) -> list[str]:
    spec = GUARD_BUILD_SPECS[spec_key]
    args = ["--guard", spec["cli_guard"]]
    if spec["base_url"] and spec["model"]:
        args.extend([
            "--guard-base-url", spec["base_url"],
            "--guard-model", spec["model"],
            "--guard-max-tokens", str(spec["max_tokens"]),
        ])
    if spec["kwargs"]:
        args.extend(["--guard-kwargs-json", json.dumps(spec["kwargs"], sort_keys=True)])
    return args
