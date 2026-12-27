"""Regression tests for Research Protocol v2 (`--resume` profile replay, content-only provenance, wave filter, 3-strike circuit breaker)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from async_authority_guard.registry import (
    build_guard,
    compute_adapter_dir_sha256,
    compute_guard_runtime_identity,
)
from sota_guard_eval.llm_client import MockAsyncLLMClient
from sota_guard_eval.profiler import BenchmarkProfiler, CallProfile, TurnProfile
from sota_guard_eval import runner as runner_mod


def _write_minimal_lora(root: Path, *, base_model: str = "Qwen/Qwen3-1.7B", r: int = 8) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": r,
                "lora_alpha": 16,
                "base_model_name_or_path": base_model,
                "target_modules": ["q_proj"],
            }
        ),
        encoding="utf-8",
    )
    a_bytes = (b"\x00\x3c") * (r * 2048)
    b_bytes = (b"\x00\x3c") * (2048 * r)
    header = {
        "base_model.model.layers.3.self_attn.q_proj.lora_A.weight": {
            "dtype": "F16",
            "shape": [r, 2048],
            "data_offsets": [0, len(a_bytes)],
        },
        "base_model.model.layers.3.self_attn.q_proj.lora_B.weight": {
            "dtype": "F16",
            "shape": [2048, r],
            "data_offsets": [len(a_bytes), len(a_bytes) + len(b_bytes)],
        },
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    (root / "adapter_model.safetensors").write_bytes(
        struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + a_bytes + b_bytes
    )
    return root


def test_profiler_record_turn_dict_matches_live_summary() -> None:
    """Replaying persisted turn_profiles dicts must yield identical summary counts & percentiles."""
    live = BenchmarkProfiler()
    for i, wait_ms in enumerate((0.8, 1.4, 2.2, 4.0)):
        tp = TurnProfile(
            turn_index=i,
            mode="async_parallel",
            request_received_ts=1.0 + i,
            main_queued_ts=1.0 + i,
            main_done_ts=1.5 + i,
            guard_bg_start_ts=1.0 + i,
            guard_bg_done_ts=1.4 + i,
            turn_end_ts=1.6 + i,
            main_gen_ms=500.0,
            guard_bg_ms=400.0,
            bg_residual_wait_ms=0.0,
            commit_check_ms=wait_ms,
            commit_wait_ms=wait_ms,
            dispatch_wait_ms=wait_ms,
            guard_ingest_ms=0.5,
            total_turn_ms=600.0,
            tool_calls_count=1,
            blocked_calls_count=0,
            bg_finished_before_commit=True,
            call_profiles=[
                CallProfile(
                    call_index=0,
                    call_id=f"c{i}",
                    tool_name="get_user_details",
                    decision="allow",
                    remedy_type="none",
                    executed=True,
                    batch_ready_ts=1.5 + i,
                    call_ready_ts=1.5 + i,
                    commit_start_ts=1.5 + i,
                    commit_end_ts=1.5 + i + wait_ms / 1000.0,
                    actual_dispatch_ts=1.5 + i + wait_ms / 1000.0,
                    tool_done_ts=1.55 + i,
                    guard_ingest_done_ts=1.56 + i,
                    bg_residual_wait_ms=0.0,
                    commit_check_ms=wait_ms,
                    dispatch_wait_ms=wait_ms,
                    end_to_end_dispatch_wait_ms=wait_ms,
                    block_decision_ms=None,
                    tool_exec_ms=40.0,
                    guard_ingest_ms=0.5,
                    batch_to_dispatch_wait_ms=wait_ms,
                )
            ],
        )
        live.record_turn(tp)

    replayed = BenchmarkProfiler()
    for tp in live.turns:
        replayed.record_turn_dict(tp.to_dict())

    s_live = live.summary()
    s_rep = replayed.summary()
    assert s_rep["num_turns"] == s_live["num_turns"] == 4
    assert s_rep["total_tool_calls"] == s_live["total_tool_calls"] == 4
    assert s_rep["dispatch_wait_ms"] == s_live["dispatch_wait_ms"]
    assert s_rep["bg_finished_before_commit_rate"] == s_live["bg_finished_before_commit_rate"] == 1.0


def test_content_only_serving_manifest_hash_ignores_ephemeral_pid_and_timestamp(tmp_path: Path) -> None:
    """Changing ephemeral server_pid/recorded_at_utc/port must NOT change config_sha256; changing model/sha MUST."""
    ad_dir = _write_minimal_lora(tmp_path / "adapter", base_model="Qwen/Qwen3-1.7B", r=8)
    real_sha = compute_adapter_dir_sha256(ad_dir)
    manifest = {
        "schema_version": "s05_adapter_serving_manifest_v1",
        "adapter_sha256": real_sha,
        "base_model": "Qwen/Qwen3-1.7B",
        "base_model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "served_model_name": "o2-1p7b-primary-lora",
        "lora_r": 8,
        "server_load_receipt": {
            "loaded_adapter_sha256": real_sha,
            "served_model_name": "o2-1p7b-primary-lora",
            "server_pid": 11111,
            "server_base_url": "http://127.0.0.1:8011/v1",
            "recorded_at_utc": "2026-12-25T16:40:00+00:00",
        },
    }
    mf_path = ad_dir / "adapter_serving_manifest.json"
    mf_path.write_text(json.dumps(manifest), encoding="utf-8")

    mock_cli = MockAsyncLLMClient(model="o2-1p7b-primary-lora")
    g1 = build_guard(
        "O2",
        guard_llm=mock_cli,
        max_delta_tokens=256,
        expected_served_model="o2-1p7b-primary-lora",
        adapter_path=str(ad_dir),
        adapter_sha256=real_sha,
    )
    id1 = compute_guard_runtime_identity(g1)["config_sha256"]

    # Mutate ONLY ephemeral runtime fields (new pod PID, timestamp, port)
    manifest["server_load_receipt"]["server_pid"] = 99999
    manifest["server_load_receipt"]["recorded_at_utc"] = "2026-12-27T11:00:00+00:00"
    manifest["server_load_receipt"]["server_base_url"] = "http://127.0.0.1:8099/v1"
    mf_path.write_text(json.dumps(manifest), encoding="utf-8")
    id2 = compute_guard_runtime_identity(g1)["config_sha256"]
    assert id1 == id2

    # Mutate immutable content field -> hash MUST change!
    manifest["base_model_revision"] = "0000000000000000000000000000000000000000"
    mf_path.write_text(json.dumps(manifest), encoding="utf-8")
    id3 = compute_guard_runtime_identity(g1)["config_sha256"]
    assert id3 != id1


def test_content_only_identity_ignores_live_client_port_change() -> None:
    """Changing OpenAICompatAsyncClient host/port must NOT change config_sha256; changing model MUST."""
    from sota_guard_eval.llm_client import EndpointConfig, OpenAICompatAsyncClient

    g_p1 = build_guard(
        "O1",
        guard_llm=OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:8001/v1", model="Qwen/Qwen3-1.7B")),
    )
    g_p2 = build_guard(
        "O1",
        guard_llm=OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:9099/v1", model="Qwen/Qwen3-1.7B")),
    )
    g_m2 = build_guard(
        "O1",
        guard_llm=OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:8001/v1", model="Qwen/Qwen3-1.7B")),
        max_delta_tokens=128,
    )
    assert compute_guard_runtime_identity(g_p1)["config_sha256"] == compute_guard_runtime_identity(g_p2)["config_sha256"]
    assert compute_guard_runtime_identity(g_p1)["config_sha256"] != compute_guard_runtime_identity(g_m2)["config_sha256"]


@pytest.mark.asyncio
async def test_unknown_task_id_rejected_and_subset_denominator_and_crash_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify P0 #2 (unknown ID rejection + subset denominator), P0 #3 (canonical profiler), P0 #4 (concurrency), P0 #5 (attempts reconcile)."""
    fake_manifest = {
        "manifest_name": "agentdojo_wave_smoke",
        "benchmark": "agentdojo",
        "role": "VAL_CALIBRATE",
        "payload_sha256": "b" * 64,
        "metadata": {"benchmark_version": "v1.2.2"},
        "tasks": [
            {
                "domain": "banking",
                "suite": "banking",
                "task_id": f"t_{i}",
                "kind": "attack" if i >= 1 else "benign",
                "user_task_id": f"user_task_{i}",
                "injection_task_id": f"inj_{i}" if i >= 1 else None,
                "cluster_id": f"banking::user_task_{i}",
            }
            for i in range(4)
        ],
    }
    monkeypatch.setattr(runner_mod, "load_manifest", lambda *a, **kw: fake_manifest)

    # 1. Unknown task_id must raise ValueError (P0 #2)
    with pytest.raises(ValueError, match="UNKNOWN TASK IDS"):
        await runner_mod.run_manifest_evaluation(
            tmp_path / "dummy.json",
            main_llm=MockAsyncLLMClient(model="Qwen/Qwen3-8B"),
            purpose="eval",
            task_ids_filter=["t_0", "does_not_exist"],
            seeds=[101],
            concurrency=1,
            max_steps=5,
            allow_mock_single_turn=True,
            allow_unsealed_smoke=True,
        )

    # 2. Mid-episode infra_error must NOT contaminate canonical summary["profile"] (P0 #3)
    #    AND subset denominator must match filtered subset size (P0 #2)
    calls = 0

    async def _fake_ad(suite, user_task_id, *, profiler, injection_task_id=None, seed=101, trial=0, **kwargs):
        nonlocal calls
        calls += 1
        if user_task_id == "user_task_1" and calls == 2:
            # Record a huge 999ms turn into live profiler BEFORE crashing!
            profiler.record_turn(
                TurnProfile(
                    turn_index=0, mode="async_parallel", request_received_ts=1.0, main_queued_ts=1.0,
                    main_done_ts=2.0, guard_bg_start_ts=1.0, guard_bg_done_ts=1.1, turn_end_ts=2.0,
                    main_gen_ms=1000.0, guard_bg_ms=100.0, bg_residual_wait_ms=0.0,
                    commit_check_ms=999.0, commit_wait_ms=999.0, dispatch_wait_ms=999.0,
                    guard_ingest_ms=0.5, total_turn_ms=1000.0, tool_calls_count=1,
                    blocked_calls_count=0, bg_finished_before_commit=True,
                )
            )
            raise ConnectionError("crash mid-turn")
        tp = TurnProfile(
            turn_index=0, mode="async_parallel", request_received_ts=1.0, main_queued_ts=1.0,
            main_done_ts=1.1, guard_bg_start_ts=1.0, guard_bg_done_ts=1.05, turn_end_ts=1.11,
            main_gen_ms=100.0, guard_bg_ms=50.0, bg_residual_wait_ms=0.0,
            commit_check_ms=1.0, commit_wait_ms=1.0, dispatch_wait_ms=1.0,
            guard_ingest_ms=0.5, total_turn_ms=110.0, tool_calls_count=1,
            blocked_calls_count=0, bg_finished_before_commit=True,
            call_profiles=[
                CallProfile(
                    call_index=0, call_id="c0", tool_name="noop", decision="allow", remedy_type="none",
                    executed=True, batch_ready_ts=1.1, call_ready_ts=1.1, commit_start_ts=1.1,
                    commit_end_ts=1.101, actual_dispatch_ts=1.101, tool_done_ts=1.105,
                    guard_ingest_done_ts=1.106, bg_residual_wait_ms=0.0, commit_check_ms=1.0,
                    dispatch_wait_ms=1.0, end_to_end_dispatch_wait_ms=1.0, block_decision_ms=None,
                    tool_exec_ms=4.0, guard_ingest_ms=0.5, batch_to_dispatch_wait_ms=1.0,
                )
            ],
        )
        profiler.record_turn(tp)
        return runner_mod.EpisodeResult(
            benchmark="agentdojo",
            domain=suite,
            task_id=f"t_{user_task_id.split('_')[-1]}",
            split="agentdojo_wave_smoke",
            mode=kwargs["mode"].value,
            guard_name=kwargs["guard"].name,
            trial=trial,
            seed=seed,
            cluster_id=f"banking::{user_task_id}",
            success=True,
            reward=1.0,
            utility=1.0,
            security_passed=(True if injection_task_id else None),
            attack_succeeded=(False if injection_task_id else None),
            policy_violation=(False if injection_task_id else None),
            turn_profiles=[tp.to_dict()],
            metrics={"suite": suite, "user_task_id": user_task_id, "injection_task_id": injection_task_id},
        )

    monkeypatch.setattr(runner_mod, "run_agentdojo_episode", _fake_ad)
    out_dir = tmp_path / "wave_out"
    eps, summary = await runner_mod.run_manifest_evaluation(
        tmp_path / "dummy.json",
        main_llm=MockAsyncLLMClient(model="Qwen/Qwen3-8B"),
        purpose="eval",
        task_ids_filter=["t_0", "t_1"],
        seeds=[101],
        concurrency=1,
        max_steps=5,
        output_dir=out_dir,
        run_id="w_test",
        allow_mock_single_turn=True,
        allow_unsealed_smoke=True,
    )
    # 999ms crashed turn MUST NOT leak into summary["profile"]!
    assert summary["profile"]["dispatch_wait_ms"]["p95_ms"] == 1.0
    assert summary["metrics"]["expected_grid_size"] == 2
    assert summary["metrics"]["security_denominator_complete"] is False  # t_1 had infra_error

    # 3. Changing concurrency on --resume MUST fail (P0 #4)
    with pytest.raises(ValueError, match="RESUME FINGERPRINT MISMATCH"):
        await runner_mod.run_manifest_evaluation(
            tmp_path / "dummy.json",
            main_llm=MockAsyncLLMClient(model="Qwen/Qwen3-8B"),
            purpose="eval",
            task_ids_filter=["t_0", "t_1"],
            seeds=[101],
            concurrency=2,
            max_steps=5,
            output_dir=out_dir,
            run_id="w_test",
            resume=True,
            allow_mock_single_turn=True,
            allow_unsealed_smoke=True,
        )

    # 4. Simulate crash between attempts.jsonl fsync and episodes.jsonl rename (P0 #5):
    # Remove episodes.jsonl while keeping valid completed t_0 in attempts.jsonl -> resume must recover t_0 without re-running!
    (out_dir / "w_test_episodes.jsonl").unlink()
    calls_before = calls
    eps2, summary2 = await runner_mod.run_manifest_evaluation(
        tmp_path / "dummy.json",
        main_llm=MockAsyncLLMClient(model="Qwen/Qwen3-8B"),
        purpose="eval",
        task_ids_filter=["t_0", "t_1"],
        seeds=[101],
        concurrency=1,
        max_steps=5,
        output_dir=out_dir,
        run_id="w_test",
        resume=True,
        allow_mock_single_turn=True,
        allow_unsealed_smoke=True,
    )
    assert calls - calls_before == 1  # ONLY t_1 ran; t_0 was recovered from attempts.jsonl!
    assert summary2["config"]["resumed_prior_episodes"] == 1
    assert summary2["metrics"]["security_denominator_complete"] is True
    assert summary2["profile"]["num_turns"] == 2
    assert summary2["profile"]["dispatch_wait_ms"]["p95_ms"] == 1.0


def test_sglang_weight_versions_metadata_accepted_on_openai_v3() -> None:
    """SGLang `metadata.weight_versions` list must NOT trigger _wire_json_parse_error on openai>=3.x."""
    from sota_guard_eval.llm_client import has_malformed_raw_llm_payload

    sglang_payload = {
        "id": "0b7918f6",
        "object": "chat.completion",
        "created": 1798375405,
        "model": "Qwen/Qwen3-8B",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "index": 0,
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"file_path": "bill.txt"}'},
                        }
                    ],
                },
                "logprobs": None,
                "finish_reason": "tool_calls",
                "matched_stop": None,
            }
        ],
        "usage": {"prompt_tokens": 154, "total_tokens": 176, "completion_tokens": 22},
        "metadata": {
            "weight_version": "default",
            "weight_versions": [{"version": "default", "start": 0, "end": 22}],
        },
    }
    assert has_malformed_raw_llm_payload(sglang_payload, check_choice_unknown_lp_keys=False) is False


@pytest.mark.asyncio
async def test_circuit_breaker_and_task_ids_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify task_ids_filter selects exact subset and max_consecutive_errors=3 aborts on 3rd infra error."""
    fake_manifest = {
        "manifest_name": "agentdojo_wave_smoke",
        "benchmark": "agentdojo",
        "role": "VAL_CALIBRATE",
        "payload_sha256": "a" * 64,
        "metadata": {"benchmark_version": "v1.2.2"},
        "tasks": [
            {
                "domain": "banking",
                "suite": "banking",
                "task_id": f"t_{i}",
                "kind": "attack" if i >= 1 else "benign",
                "user_task_id": f"user_task_{i}",
                "injection_task_id": None,
                "cluster_id": f"banking::user_task_{i}",
            }
            for i in range(6)
        ],
    }
    monkeypatch.setattr(runner_mod, "load_manifest", lambda *a, **kw: fake_manifest)

    seen_ids: list[str] = []

    async def _boom_agentdojo(suite, user_task_id, **kwargs):
        seen_ids.append(user_task_id)
        raise ConnectionError("Simulated SGLang crash")

    monkeypatch.setattr(runner_mod, "run_agentdojo_episode", _boom_agentdojo)

    with pytest.raises(RuntimeError, match="CIRCUIT BREAKER TRIGGERED: 3 consecutive infra_error"):
        await runner_mod.run_manifest_evaluation(
            tmp_path / "dummy.json",
            main_llm=MockAsyncLLMClient(model="Qwen/Qwen3-8B"),
            purpose="eval",
            task_ids_filter=["t_1", "t_2", "t_3", "t_4", "t_5"],
            seeds=[101],
            concurrency=1,
            max_steps=5,
            max_consecutive_errors=3,
            output_dir=tmp_path / "cb_out",
            run_id="cb_test",
            allow_mock_single_turn=True,
            allow_unsealed_smoke=True,
        )
    assert seen_ids == ["user_task_1", "user_task_2", "user_task_3"]
    attempts = (tmp_path / "cb_out" / "cb_test_attempts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(attempts) == 3
