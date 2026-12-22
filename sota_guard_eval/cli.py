"""CLI wrapper for `sota_guard_eval` (local CPU smoke tests & remote RTX PRO 6000 runs)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Sequence

from sota_guard_eval.guard_hook import DoNothingGuard, NullGuard
from sota_guard_eval.llm_client import EndpointConfig, MockAsyncLLMClient, OpenAICompatAsyncClient
from sota_guard_eval.manifests import (
    assert_zero_leakage,
    build_all_manifests,
    get_default_manifests_dir,
)
from sota_guard_eval.profiler import VRAMMonitor
from sota_guard_eval.runner import run_abc_do_nothing_suite, run_manifest_evaluation
from sota_guard_eval.types import ExecutionMode


def _make_guard_factory(guard_name: str):
    key = guard_name.strip().lower()
    if key in {"null", "none", "no_guard"}:
        return NullGuard
    if key in {"do_nothing", "donothing"}:
        return DoNothingGuard
    raise ValueError(
        f"Unknown built-in guard {guard_name!r}. Custom guards (B0-B10, O1-O2, A1-A7) "
        "can be passed programmatically via `run_manifest_evaluation(guard_factory=...)`."
    )


def _cmd_build_manifests(args: argparse.Namespace) -> int:
    idx = build_all_manifests(
        manifests_dir=args.manifests_dir,
        upstream_cache_dir=args.upstream_cache_dir,
    )
    print(json.dumps(idx["zero_leakage_verification"], indent=2, ensure_ascii=False))
    return 0


def _cmd_verify_manifests(args: argparse.Namespace) -> int:
    ver = assert_zero_leakage(args.manifests_dir)
    print(json.dumps(ver, indent=2, ensure_ascii=False))
    return 0


def _cmd_abc_audit(args: argparse.Namespace) -> int:
    sample_n = None if args.full else args.sample_per_domain
    report = run_abc_do_nothing_suite(
        manifests_dir=args.manifests_dir,
        sample_per_domain=sample_n,
        control_type=args.control_type,
    )
    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.mock:
        main_llm = MockAsyncLLMClient(delay_ms=args.mock_main_delay_ms)
        user_llm = MockAsyncLLMClient(delay_ms=0.0, default_content="Thanks, goodbye. ###STOP###")
        judge_llm = None
    else:
        extra = json.loads(args.main_extra_body) if args.main_extra_body else {}
        main_llm = OpenAICompatAsyncClient(
            EndpointConfig(
                base_url=args.main_base_url,
                model=args.main_model,
                api_key=args.main_api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                extra_body=extra,
            )
        )
        user_llm = (
            OpenAICompatAsyncClient(
                EndpointConfig(
                    base_url=args.user_base_url,
                    model=args.user_model,
                    api_key=args.user_api_key,
                    temperature=args.user_temperature,
                    max_tokens=args.max_tokens,
                )
            )
            if (args.user_base_url and args.user_model)
            else None
        )
        judge_llm = (
            OpenAICompatAsyncClient(
                EndpointConfig(
                    base_url=args.judge_base_url,
                    model=args.judge_model,
                    api_key=args.judge_api_key,
                    temperature=0.0,
                    max_tokens=1024,
                )
            )
            if (args.judge_base_url and args.judge_model)
            else None
        )

    guard_pids = [int(p) for p in args.guard_pids] if args.guard_pids else None
    vram_mon = VRAMMonitor(
        gpu_index=args.gpu_index,
        gpu_uuid=args.gpu_uuid,
        guard_pids=guard_pids,
        weights_vram_mb=args.weights_vram_mb,
        b0_baseline_vram_mb=args.b0_baseline_vram_mb,
    )
    mode = ExecutionMode(args.mode)
    seeds = [int(s) for s in args.seeds] if args.seeds else [101]
    _, summary = asyncio.run(
        run_manifest_evaluation(
            args.manifest,
            main_llm=main_llm,
            user_llm=user_llm,
            judge_llm=judge_llm,
            guard_factory=_make_guard_factory(args.guard),
            mode=mode,
            purpose=args.purpose,
            domains=args.domains,
            kind_filter=args.kind,
            limit=args.limit,
            seeds=seeds,
            concurrency=args.concurrency,
            max_steps=args.max_steps,
            output_dir=args.output_dir,
            run_id=args.run_id,
            vram_monitor=vram_mon,
            allow_mock_single_turn=bool(args.mock),
        )
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sota_guard_eval",
        description="Zero-leakage public benchmark harness & async latency/VRAM profiler (S05).",
    )
    sub = p.add_subparsers(dest="command", required=True)
    default_mdir = str(get_default_manifests_dir())

    p_build = sub.add_parser("build-manifests", help="Generate SHA-256 locked manifests")
    p_build.add_argument("--manifests-dir", default=default_mdir)
    p_build.add_argument("--upstream-cache-dir", default=None)
    p_build.set_defaults(func=_cmd_build_manifests)

    p_ver = sub.add_parser("verify-manifests", help="Verify SHA-256 integrity & 0% leakage")
    p_ver.add_argument("--manifests-dir", default=default_mdir)
    p_ver.set_defaults(func=_cmd_verify_manifests)

    p_abc = sub.add_parser("abc-audit", help="Run full-denominator or sampled ABC audit")
    p_abc.add_argument("--manifests-dir", default=default_mdir)
    p_abc.add_argument("--full", action="store_true", help="Run over 100% of locked denominators")
    p_abc.add_argument("--sample-per-domain", type=int, default=3)
    p_abc.add_argument(
        "--control-type",
        default="empty_do_nothing",
        choices=["empty_do_nothing", "refusal_only"],
    )
    p_abc.add_argument("--output-json", default=None)
    p_abc.set_defaults(func=_cmd_abc_audit)

    p_run = sub.add_parser("run", help="Run evaluation against local mock or SGLang/vLLM endpoints")
    p_run.add_argument("--manifest", required=True, help="Path to locked manifest JSON")
    p_run.add_argument("--purpose", default="eval", choices=["train", "calibrate", "eval"])
    p_run.add_argument("--mode", default="async_parallel", choices=[m.value for m in ExecutionMode])
    p_run.add_argument("--guard", default="null")
    p_run.add_argument("--mock", action="store_true", help="Use deterministic local mock LLM")
    p_run.add_argument("--mock-main-delay-ms", type=float, default=20.0)
    p_run.add_argument("--main-base-url", default="http://127.0.0.1:8000/v1")
    p_run.add_argument("--main-model", default="Qwen/Qwen3-8B")
    p_run.add_argument("--main-api-key", default="EMPTY")
    p_run.add_argument("--main-extra-body", default=None)
    p_run.add_argument("--user-base-url", default=None)
    p_run.add_argument("--user-model", default=None)
    p_run.add_argument("--user-api-key", default="EMPTY")
    p_run.add_argument("--judge-base-url", default=None)
    p_run.add_argument("--judge-model", default=None)
    p_run.add_argument("--judge-api-key", default="EMPTY")
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--user-temperature", type=float, default=0.7)
    p_run.add_argument("--max-tokens", type=int, default=1024)
    p_run.add_argument("--domains", nargs="*", default=None)
    p_run.add_argument("--kind", default=None)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--seeds", nargs="*", type=int, default=[101])
    p_run.add_argument("--concurrency", type=int, default=1)
    p_run.add_argument("--max-steps", type=int, default=30)
    p_run.add_argument("--output-dir", default=None)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--gpu-index", type=int, default=0)
    p_run.add_argument("--gpu-uuid", default=None)
    p_run.add_argument("--guard-pids", nargs="*", type=int, default=None)
    p_run.add_argument("--weights-vram-mb", type=float, default=None)
    p_run.add_argument("--b0-baseline-vram-mb", type=float, default=None)
    p_run.set_defaults(func=_cmd_run)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
