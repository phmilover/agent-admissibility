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
import re
import signal
import subprocess
import sys
import time
from typing import Iterator, Sequence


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


_CANONICAL_PORT_RE = re.compile(r"^[1-9][0-9]{0,4}\Z")


def validate_canonical_tcp_port_token(port_token: object) -> int:
    """Validate an unpadded base-10 TCP port token (`1..65535`, no leading zeros/signs/whitespace/LF; P13-06)."""
    if not isinstance(port_token, str) or not _CANONICAL_PORT_RE.fullmatch(port_token):
        raise ValueError(
            f"Invalid/non-canonical --port {port_token!r}; expected unpadded decimal integer in 1..65535 (P13-06)."
        )
    port_num = int(port_token)
    if port_num < 1 or port_num > 65535:
        raise ValueError(
            f"Out-of-range --port {port_token!r}; expected integer in 1..65535 (P13-06)."
        )
    return port_num


def validate_serving_stub_cli_tokens(argv: Sequence[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Shared strict CLI flag parser/validator used by BOTH launcher `_main` AND `_verify_live_serving_manifest` (P11-07)."""
    tok_list = list(argv) if argv is not None else list(sys.argv[1:])
    if "--" in tok_list:
        raise ValueError("End-of-options separator `--` in serving args is forbidden (P10-06/P11-07).")

    # Enforce strict single-occurrence & no-alias-mixing BEFORE argparse sees tokens (P11-07)!
    single_flags = (
        "--base-model",
        "--base-model-revision",
        "--host",
        "--port",
        "--lora-paths",
        "--expected-adapter-sha256",
    )
    forbidden_alias_flags = frozenset(
        {
            "-p",
            "--model-path",
            "--model",
            "--revision",
            "--lora-modules",
            "--loaded-adapter-sha256",
            "--expected-adapter-map",
        }
    )
    seen_counts: dict[str, int] = {f: 0 for f in single_flags}
    idx = 0
    while idx < len(tok_list):
        tok = tok_list[idx]
        flag_name = tok.split("=", 1)[0]
        if flag_name in forbidden_alias_flags:
            raise ValueError(
                f"Conflicting/aliased reserved serving flag {flag_name!r} is forbidden in serving_stub argv (P10-06/P11-07)."
            )
        if flag_name in seen_counts:
            seen_counts[flag_name] += 1
            if seen_counts[flag_name] > 1:
                raise ValueError(
                    f"Duplicate serving CLI flag {flag_name!r} is forbidden (P10-06/P11-07)."
                )
            # If value is separate token (`--flag val`), ensure there is no extra bare token for `--lora-paths`
            if "=" not in tok:
                if idx + 1 >= len(tok_list) or tok_list[idx + 1].startswith("-"):
                    raise ValueError(f"Missing value for serving CLI flag {flag_name!r} (P11-07).")
                idx += 2
                continue
        idx += 1

    class _RaisingParser(argparse.ArgumentParser):
        def error(self, message: str) -> None:  # type: ignore[override]
            raise ValueError(f"serving_stub CLI validation error: {message}")

    p = _RaisingParser(prog="async_authority_guard.serving_stub", add_help=False, allow_abbrev=False)
    p.add_argument("--base-model", required=True, action=_SingleValueAction)
    p.add_argument("--base-model-revision", required=True, action=_SingleValueAction)
    p.add_argument("--host", required=True, action=_SingleValueAction)
    p.add_argument("--port", required=True, action=_SingleValueAction)
    p.add_argument("--lora-paths", required=True, action=_SingleValueAction)
    p.add_argument("--expected-adapter-sha256", required=True, action=_SingleValueAction)
    p.add_argument("--stdin-bundle", action="store_true")
    p.add_argument("--launch-sglang", action="store_true")
    args, extra_sglang_args = p.parse_known_args(tok_list)
    if extra_sglang_args and not args.launch_sglang:
        raise ValueError(f"Unrecognized arguments: {extra_sglang_args}")
    for tok in extra_sglang_args:
        if tok == "--":
            raise ValueError("End-of-options separator `--` in extra serving args is forbidden (P10-06/P11-07).")
        if not tok.startswith("-") and "=" in tok:
            raise ValueError(
                f"Unexpected positional key=value argument {tok!r} in extra serving args is forbidden (P11-07)."
            )
        flag_name = tok.split("=", 1)[0]
        if flag_name in _RESERVED_LAUNCH_FLAGS:
            raise ValueError(
                f"Conflicting/duplicate reserved serving flag {flag_name!r} in extra args is forbidden (P10-06/P11-07)."
            )
    if "=" not in args.lora_paths:
        raise ValueError("Invalid --lora-paths format; expected <served_name>=<adapter_dir>")
    lora_alias, lora_dir_tok = args.lora_paths.split("=", 1)
    if not lora_alias or lora_alias != lora_alias.strip() or not lora_dir_tok or lora_dir_tok != lora_dir_tok.strip():
        raise ValueError(f"Invalid/whitespace-padded --lora-paths {args.lora_paths!r} (P13-06).")
    # P12-06, P12-07b & P13-06: Reject padded/whitespace/LF host, port, base_model, SHAs & revisions (NO coercion!)
    if not isinstance(args.host, str) or not args.host or args.host != args.host.strip():
        raise ValueError(f"Invalid/whitespace-padded --host {args.host!r} (P12-06).")
    args.port = validate_canonical_tcp_port_token(args.port)
    if not isinstance(args.base_model, str) or not args.base_model or args.base_model != args.base_model.strip():
        raise ValueError(f"Invalid/whitespace-padded --base-model {args.base_model!r} (P12-06).")
    if not isinstance(args.base_model_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", args.base_model_revision):
        raise ValueError(
            f"Invalid/padded --base-model-revision {args.base_model_revision!r}; expected unpadded lowercase 40-hex (P12-07)."
        )
    if not isinstance(args.expected_adapter_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", args.expected_adapter_sha256):
        raise ValueError(
            f"Invalid/padded --expected-adapter-sha256 {args.expected_adapter_sha256!r}; expected unpadded lowercase 64-hex (P12-07)."
        )
    return args, extra_sglang_args


def _main(argv: list[str] | None = None) -> int:
    try:
        args, extra_sglang_args = validate_serving_stub_cli_tokens(argv)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    _, adir_str = args.lora_paths.split("=", 1)

    from async_authority_guard.registry import (
        PINNED_APPROVED_BASE_MODELS,
        validate_and_hash_lora_safetensors_bytes,
        validate_and_hash_lora_safetensors_dir,
    )

    pinned = PINNED_APPROVED_BASE_MODELS.get(args.base_model)
    if pinned is not None and args.base_model_revision != pinned["revision"]:
        raise SystemExit(
            f"base-model-revision mismatch for {args.base_model}: "
            f"{args.base_model_revision!r} != {pinned['revision']!r}"
        )

    exp_sha = args.expected_adapter_sha256
    if args.stdin_bundle:
        raw_line = sys.stdin.readline()
        if not raw_line:
            raise SystemExit("Missing stdin LoRA bundle payload")
        from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

        payload = loads_json_strict_no_dup_keys(raw_line)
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
