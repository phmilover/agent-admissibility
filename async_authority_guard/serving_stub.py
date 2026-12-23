"""Minimal Seatbelt-safe verified LoRA serving process stub for offline unit tests (P8-06).

Validates the LoRA safetensors adapter, pinned base-model revision, and exact `--expected-adapter-sha256`
on startup (reading from disk directly OR via `--stdin-bundle` when parent pytest runs inside a
zero-write read-only sandbox with in-memory `/__s05_memtmp__/` tmp_path), emits `READY`, and stays
alive as an independent OS process whose immutable kernel argv binds `--host`, `--port`,
`--base-model`, `--base-model-revision`, `--lora-paths <served>=<dir>`, and
`--expected-adapter-sha256 <64-hex>`.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Iterator


class _SingleValueAction(argparse.Action):
    """Reject duplicate CLI flags (`--port 18199 --port 18200`, etc.; P10-06)."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        seen_attr = f"_seen_{self.dest}"
        if getattr(namespace, seen_attr, False):
            parser.error(f"Duplicate CLI flag {option_string or self.dest!r} is forbidden (P10-06).")
        setattr(namespace, seen_attr, True)
        setattr(namespace, self.dest, values)


_RESERVED_LAUNCH_FLAGS: frozenset[str] = frozenset(
    {
        "--host",
        "--port",
        "-p",
        "--model-path",
        "--model",
        "--base-model",
        "--revision",
        "--base-model-revision",
        "--lora-paths",
        "--lora-modules",
        "--expected-adapter-sha256",
        "--loaded-adapter-sha256",
        "--expected-adapter-map",
    }
)


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="async_authority_guard.serving_stub")
    p.add_argument("--base-model", required=True, action=_SingleValueAction)
    p.add_argument("--base-model-revision", required=True, action=_SingleValueAction)
    p.add_argument("--host", default="127.0.0.1", action=_SingleValueAction)
    p.add_argument("--port", type=int, required=True, action=_SingleValueAction)
    p.add_argument("--lora-paths", required=True, action=_SingleValueAction)
    p.add_argument("--expected-adapter-sha256", required=True, action=_SingleValueAction)
    p.add_argument("--stdin-bundle", action="store_true")
    p.add_argument("--launch-sglang", action="store_true")
    args, extra_sglang_args = p.parse_known_args(argv)
    if extra_sglang_args and not args.launch_sglang:
        raise SystemExit(f"Unrecognized arguments: {extra_sglang_args}")
    for tok in extra_sglang_args:
        if tok == "--":
            raise SystemExit("End-of-options separator `--` in extra serving args is forbidden (P10-06).")
        flag_name = tok.split("=", 1)[0]
        if flag_name in _RESERVED_LAUNCH_FLAGS:
            raise SystemExit(
                f"Conflicting/duplicate reserved serving flag {flag_name!r} in extra args is forbidden (P10-06)."
            )

    if "=" not in args.lora_paths:
        raise SystemExit("Invalid --lora-paths format; expected <served_name>=<adapter_dir>")
    _, adir_str = args.lora_paths.split("=", 1)

    from async_authority_guard.registry import (
        PINNED_APPROVED_BASE_MODELS,
        validate_and_hash_lora_safetensors_bytes,
        validate_and_hash_lora_safetensors_dir,
    )

    pinned = PINNED_APPROVED_BASE_MODELS.get(args.base_model.strip())
    if pinned is not None and args.base_model_revision.strip().lower() != pinned["revision"]:
        raise SystemExit(
            f"base-model-revision mismatch for {args.base_model}: "
            f"{args.base_model_revision!r} != {pinned['revision']!r}"
        )

    exp_sha = args.expected_adapter_sha256.strip().lower()
    if args.stdin_bundle:
        raw_line = sys.stdin.readline()
        if not raw_line:
            raise SystemExit("Missing stdin LoRA bundle payload")
        payload = json.loads(raw_line)
        cfg_bytes = base64.b64decode(payload["adapter_config_b64"])
        st_bytes = base64.b64decode(payload["adapter_model_b64"])
        info = validate_and_hash_lora_safetensors_bytes(
            cfg_bytes,
            st_bytes,
            root=Path(adir_str),
            cfg_path=Path(adir_str) / "adapter_config.json",
            st_path=Path(adir_str) / "adapter_model.safetensors",
            expected_base_model=args.base_model,
            expected_sha256=exp_sha,
            require_pinned_sha=True,
        )
    else:
        adir = Path(adir_str).resolve()
        info = validate_and_hash_lora_safetensors_dir(
            adir,
            expected_base_model=args.base_model,
            expected_sha256=exp_sha,
            require_pinned_sha=True,
        )

    if str(info["adapter_sha256"]).lower() != exp_sha:
        raise SystemExit("Computed adapter SHA mismatch in serving_stub")

    if args.launch_sglang:
        # Production in-process SGLang launch preserving immutable verification flags in `/proc/<pid>/cmdline` (P9-06)!
        from async_authority_guard.training.train_compact_adapter import validate_pinned_hf_revision
        from sglang.srt.entrypoints.http_server import launch_server  # type: ignore[import-not-found]
        from sglang.srt.server_args import prepare_server_args  # type: ignore[import-not-found]

        validate_pinned_hf_revision(args.base_model, args.base_model_revision)
        sglang_cli = [
            "--model-path",
            args.base_model,
            "--revision",
            args.base_model_revision,
            "--host",
            args.host,
            "--port",
            str(int(args.port)),
            "--enable-lora",
            "--lora-paths",
            args.lora_paths,
            *extra_sglang_args,
        ]
        server_args = prepare_server_args(sglang_cli)
        launch_server(server_args)
        return 0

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
    host: str = "127.0.0.1",
    port: int = 18089,
    timeout_sec: float = 10.0,
) -> Iterator[int]:
    """Spawn a live verified LoRA serving stub subprocess and yield its real OS PID."""
    from async_authority_guard.registry import validate_and_hash_lora_safetensors_dir

    adir_path = Path(adapter_dir)
    info = validate_and_hash_lora_safetensors_dir(adir_path, expected_base_model=base_model)
    adapter_sha = str(info["adapter_sha256"])
    resolved_dir = str(adir_path.resolve())
    use_stdin_bundle = resolved_dir.startswith("/__s05_memtmp__/")

    cmd = [
        sys.executable,
        "-m",
        "async_authority_guard.serving_stub",
        "--base-model",
        base_model,
        "--base-model-revision",
        base_model_revision,
        "--host",
        host,
        "--port",
        str(int(port)),
        "--lora-paths",
        f"{served_model_name}={resolved_dir}",
        "--expected-adapter-sha256",
        adapter_sha,
    ]
    if use_stdin_bundle:
        cmd.append("--stdin-bundle")

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if use_stdin_bundle else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        if use_stdin_bundle:
            assert proc.stdin is not None
            bundle = {
                "adapter_config_b64": base64.b64encode(
                    (adir_path / "adapter_config.json").read_bytes()
                ).decode("ascii"),
                "adapter_model_b64": base64.b64encode(
                    (adir_path / "adapter_model.safetensors").read_bytes()
                ).decode("ascii"),
            }
            proc.stdin.write(json.dumps(bundle) + "\n")
            proc.stdin.flush()
            proc.stdin.close()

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
