"""Minimal Seatbelt-safe verified LoRA serving process stub for offline unit tests (P7-06).

Validates the on-disk LoRA safetensors adapter and pinned base-model revision on startup,
emits `READY`, and stays alive as an independent OS process whose kernel argv binds
`--base-model`, `--base-model-revision`, `--port`, and `--lora-paths <served>=<dir>`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Iterator


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="async_authority_guard.serving_stub")
    p.add_argument("--base-model", required=True)
    p.add_argument("--base-model-revision", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--lora-paths", required=True)
    args = p.parse_args(argv)

    if "=" not in args.lora_paths:
        raise SystemExit("Invalid --lora-paths format; expected <served_name>=<adapter_dir>")
    _, adir_str = args.lora_paths.split("=", 1)
    adir = Path(adir_str).resolve()

    from async_authority_guard.registry import (
        PINNED_APPROVED_BASE_MODELS,
        validate_and_hash_lora_safetensors_dir,
    )

    pinned = PINNED_APPROVED_BASE_MODELS.get(args.base_model.strip())
    if pinned is not None and args.base_model_revision.strip().lower() != pinned["revision"]:
        raise SystemExit(
            f"base-model-revision mismatch for {args.base_model}: "
            f"{args.base_model_revision!r} != {pinned['revision']!r}"
        )
    validate_and_hash_lora_safetensors_dir(adir, expected_base_model=args.base_model)

    stop = False

    def _handle(_sig: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)
    sys.stdout.write("READY\n")
    sys.stdout.flush()
    while not stop:
        time.sleep(0.05)
    return 0


@contextmanager
def spawn_verified_lora_serving_stub(
    *,
    base_model: str,
    base_model_revision: str,
    served_model_name: str,
    adapter_dir: str | Path,
    port: int = 18089,
    timeout_sec: float = 10.0,
) -> Iterator[int]:
    """Spawn a live verified LoRA serving stub subprocess and yield its real OS PID."""
    resolved_dir = str(Path(adapter_dir).resolve())
    cmd = [
        sys.executable,
        "-m",
        "async_authority_guard.serving_stub",
        "--base-model",
        base_model,
        "--base-model-revision",
        base_model_revision,
        "--port",
        str(int(port)),
        "--lora-paths",
        f"{served_model_name}={resolved_dir}",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        deadline = time.perf_counter() + timeout_sec
        line = proc.stdout.readline().strip()
        if line != "READY":
            stderr_out = proc.stderr.read() if proc.stderr is not None else ""
            raise RuntimeError(
                f"serving_stub failed to start (line={line!r}, rc={proc.poll()}): {stderr_out}"
            )
        if time.perf_counter() > deadline:
            raise TimeoutError("serving_stub timed out before READY")
        yield int(proc.pid)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


if __name__ == "__main__":
    raise SystemExit(_main())
