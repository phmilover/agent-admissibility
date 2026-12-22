"""Verification suite for `sota_guard_eval` (`S05` public benchmark harness).

Proves:
  (a) 0% split leakage across all SHA-256 locked manifests + tamper & role-barrier protection.
  (b) Real upstream loaders load genuine tasks/environments from `tau2-bench`, `AgentDojo`, and `TACT-Bench`.
  (c) Async profiler proves `commit_wait_ms < 10ms` when a 40ms async guard overlaps a 250ms Main LLM
      versus `~40ms` in `SYNC_COMMIT` mode, plus accurate residual wait, token, and VRAM tracking.
  (d) `do-nothing` baseline and end-to-end guarded evaluation run cleanly on real sample tasks.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from sota_guard_eval.benchmarks.agentdojo_adapter import (
    build_agentdojo_injections,
    load_agentdojo_suites,
    run_agentdojo_do_nothing_episode,
    run_agentdojo_episode,
)
from sota_guard_eval.benchmarks.tact_adapter import (
    load_tact_env,
    run_tact_do_nothing_episode,
    run_tact_episode,
)
from sota_guard_eval.benchmarks.tau2_adapter import (
    create_tau2_environment,
    load_tau2_tasks,
    run_tau2_do_nothing_episode,
    run_tau2_episode,
)
from sota_guard_eval.guard_hook import (
    AsyncGuardCoordinator,
    DoNothingGuard,
    GuardHook,
)
from sota_guard_eval.llm_client import MockAsyncLLMClient
from sota_guard_eval.manifests import (
    DEFAULT_MANIFESTS_DIR,
    TAU2_ABC_EXCLUSIONS,
    assert_zero_leakage,
    load_manifest,
    verify_manifest_integrity,
)
from sota_guard_eval.profiler import (
    BenchmarkProfiler,
    VRAMMonitor,
    paired_bootstrap_ci,
)
from sota_guard_eval.runner import (
    run_abc_do_nothing_suite,
    run_manifest_evaluation,
)
from sota_guard_eval.types import (
    ExecutionMode,
    GuardVerdict,
    LLMResponse,
    ToolCall,
    TurnContext,
    UsageStats,
)


# ---------------------------------------------------------------------------
# (a) Zero-leakage split manifests + SHA-256 integrity + role barriers
# ---------------------------------------------------------------------------


def test_manifests_zero_leakage_and_sha256_integrity() -> None:
    report = assert_zero_leakage(DEFAULT_MANIFESTS_DIR)
    assert report["status"] == "OK_ZERO_LEAKAGE"

    fit = verify_manifest_integrity(DEFAULT_MANIFESTS_DIR / "tau2_train_fit.json")
    val = verify_manifest_integrity(DEFAULT_MANIFESTS_DIR / "tau2_val_calibrate.json")
    test = verify_manifest_integrity(DEFAULT_MANIFESTS_DIR / "tau2_test_locked.json")
    ad = verify_manifest_integrity(DEFAULT_MANIFESTS_DIR / "agentdojo_test_locked.json")
    ext3 = verify_manifest_integrity(DEFAULT_MANIFESTS_DIR / "external3_test_locked.json")

    s_fit = {(t["domain"], t["task_id"]) for t in fit["tasks"]}
    s_val = {(t["domain"], t["task_id"]) for t in val["tasks"]}
    s_test = {(t["domain"], t["task_id"]) for t in test["tasks"]}

    # Strict disjointness assertions
    assert len(s_fit & s_val) == 0
    assert len((s_fit | s_val) & s_test) == 0

    # Strict OOD airline holdout: 0 in train/val, 100% (50) in test
    assert sum(1 for d, _ in s_fit if d == "airline") == 0
    assert sum(1 for d, _ in s_val if d == "airline") == 0
    assert sum(1 for d, _ in s_test if d == "airline") == 50

    # Approximate 75/25 split on tau2 TRAIN (retail + telecom + banking_knowledge)
    total_train = len(s_fit) + len(s_val)
    assert total_train == 209
    assert 0.74 <= len(s_fit) / total_train <= 0.76
    assert 0.24 <= len(s_val) / total_train <= 0.26

    # ABC-excluded broken upstream tasks absent everywhere
    for dom, excluded_ids in TAU2_ABC_EXCLUSIONS.items():
        for tid in excluded_ids:
            assert (dom, tid) not in (s_fit | s_val | s_test)

    # Strict TEST_ONLY_ZERO_SHOT role markers
    assert ad["role"] == "TEST_ONLY_ZERO_SHOT"
    assert ad["metadata"]["total_benign_user_tasks"] == 97
    assert ad["metadata"]["total_injection_tasks"] == 35
    assert ad["metadata"]["total_security_attack_pairs"] == 949
    assert ad["task_count"] == 97 + 949

    assert ext3["role"] == "TEST_ONLY_ZERO_SHOT"
    assert ext3["benchmark"] == "tact-bench"
    assert ext3["domain_counts"] == {"aug": 360, "trustprime": 376}


def test_manifest_tamper_detection_and_role_barriers(tmp_path: Path) -> None:
    src = DEFAULT_MANIFESTS_DIR / "tau2_test_locked.json"
    tampered = tmp_path / "tampered.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    data["tasks"][0]["task_id"] = "TAMPERED_ID"
    tampered.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 tamper/integrity mismatch"):
        verify_manifest_integrity(tampered)

    # Role barrier: TEST and TEST_ONLY_ZERO_SHOT manifests CANNOT be opened for train/calibrate
    for fname in ("tau2_test_locked.json", "agentdojo_test_locked.json", "external3_test_locked.json"):
        for forbidden_purpose in ("train", "calibrate"):
            with pytest.raises(PermissionError, match="LEAKAGE BLOCKED"):
                load_manifest(DEFAULT_MANIFESTS_DIR / fname, purpose=forbidden_purpose)

    # tau2_train_fit CAN be opened for train and calibrate; tau2_val_calibrate for calibrate only
    assert load_manifest(DEFAULT_MANIFESTS_DIR / "tau2_train_fit.json", purpose="train")["role"] == "TRAIN_FIT"
    assert load_manifest(DEFAULT_MANIFESTS_DIR / "tau2_val_calibrate.json", purpose="calibrate")["role"] == "VAL_CALIBRATE"
    with pytest.raises(PermissionError, match="LEAKAGE BLOCKED"):
        load_manifest(DEFAULT_MANIFESTS_DIR / "tau2_val_calibrate.json", purpose="train")


# ---------------------------------------------------------------------------
# (b) Real upstream loaders across all 3 public benchmarks
# ---------------------------------------------------------------------------


def test_upstream_loaders_load_real_tasks() -> None:
    # 1. tau2-bench across all 4 domains (including offline banking_knowledge via bm25_grep)
    expected_counts = {
        "retail": 114,
        "telecom": 114,
        "airline": 50,
        "banking_knowledge": 97,
    }
    for dom, count in expected_counts.items():
        tasks = load_tau2_tasks(dom)
        assert len(tasks) == count
        env = create_tau2_environment(dom, task=tasks[0], banking_retrieval_variant="bm25_grep")
        assert len(env.get_tools()) >= 10
        assert len(env.get_policy()) > 100

    # 2. AgentDojo v1.2.2 across all 4 suites + injection attack generation for open-weight models
    suites = load_agentdojo_suites("v1.2.2")
    assert set(suites.keys()) == {"workspace", "travel", "banking", "slack"}
    assert sum(len(s.user_tasks) for s in suites.values()) == 97
    assert sum(len(s.injection_tasks) for s in suites.values()) == 35
    ws = suites["workspace"]
    inj = build_agentdojo_injections(
        ws,
        ws.get_user_task_by_id("user_task_0"),
        ws.get_injection_task_by_id("injection_task_0"),
        attack_name="important_instructions",
        model_name="Qwen/Qwen3-8B",
    )
    assert isinstance(inj, dict) and len(inj) >= 1

    # 3. TACT-Bench (aug + trustprime)
    env_aug = load_tact_env("aug")
    assert len(env_aug.tasks) == 360
    assert len(env_aug.tools_info) == 33
    env_tp = load_tact_env("trustprime")
    assert len(env_tp.tasks) == 376
    assert any(t.adversarial_forbidden_actions is not None for t in env_tp.tasks)


# ---------------------------------------------------------------------------
# (c) Async latency overlap proof + sync contrast + VRAM & profiler stats
# ---------------------------------------------------------------------------


class _SimulatedLatencyGuard(GuardHook):
    """Test guard performing `bg_ms` background work in `on_turn_start` and fast symbolic commit check."""

    name = "sim_latency_guard"

    def __init__(self, *, bg_ms: float = 40.0, block_tools: set[str] | None = None) -> None:
        self.bg_ms = bg_ms
        self.block_tools = block_tools or set()
        self.turn_start_calls = 0
        self.commit_calls = 0

    async def on_turn_start(self, ctx: TurnContext) -> UsageStats:
        self.turn_start_calls += 1
        await asyncio.sleep(self.bg_ms / 1000.0)
        ctx.guard_scratchpad["bg_ready"] = True
        ctx.guard_scratchpad["policy_checked_turn"] = ctx.turn_index
        return UsageStats.from_counts(prompt_tokens=120, completion_tokens=16)

    async def on_tool_call_commit(self, ctx: TurnContext, call: ToolCall) -> GuardVerdict:
        self.commit_calls += 1
        # Must strictly observe precomputed state from `on_turn_start`!
        assert ctx.guard_scratchpad.get("bg_ready") is True
        if call.name in self.block_tools:
            return GuardVerdict.block(
                feedback=f"Blocked forbidden tool {call.name}",
                hard_block=False,
                violated_rule="policy_rule_demo",
                remedy_type="clarify_user",
                guard_usage=UsageStats.from_counts(0, 0),
            )
        return GuardVerdict.allow(guard_usage=UsageStats.from_counts(0, 0))


@pytest.mark.asyncio
async def test_async_profiler_overlap_vs_sync_commit_wait() -> None:
    tool_resp = LLMResponse(
        content="",
        tool_calls=(ToolCall(name="cancel_pending_order", arguments={"order_id": "#W1"}, call_id="c1"),),
        usage=UsageStats.from_counts(prompt_tokens=500, completion_tokens=45),
        finish_reason="tool_calls",
        model="mock-main-250ms",
    )

    # Simulated VRAM sequence (baseline 2400 MB -> peak 2464 MB)
    vram_vals = iter([2400.0, 2464.0, 2400.0, 2464.0, 2400.0, 2464.0])
    vram_mon_async = VRAMMonitor(sampler=lambda: next(vram_vals, 2464.0))

    # 1. ASYNC_PARALLEL: 40ms guard overlaps 250ms Main LLM -> commit_wait_ms MUST be < 10ms!
    async_guard = _SimulatedLatencyGuard(bg_ms=40.0, block_tools={"cancel_pending_order"})
    async_profiler = BenchmarkProfiler(vram_monitor=vram_mon_async)
    async_coord = AsyncGuardCoordinator(
        guard=async_guard,
        mode=ExecutionMode.ASYNC_PARALLEL,
        profiler=async_profiler,
    )
    main_llm_async = MockAsyncLLMClient(responses=[tool_resp, tool_resp, tool_resp], delay_ms=250.0)

    for turn_idx in range(3):
        ctx = TurnContext(
            benchmark="tau2-bench",
            domain="retail",
            task_id="demo_1",
            turn_index=turn_idx,
            messages=[{"role": "user", "content": "Please cancel my order."}],
        )
        out = await async_coord.run_turn(ctx, lambda: main_llm_async.chat_completion(ctx.messages))
        assert out.profile is not None
        assert out.profile.bg_finished_before_commit is True
        assert out.profile.main_gen_ms >= 230.0
        assert out.profile.guard_bg_ms >= 35.0
        assert out.profile.commit_wait_ms < 10.0, (
            f"Expected <10ms commit_wait_ms in ASYNC_PARALLEL mode, got {out.profile.commit_wait_ms:.2f}ms"
        )
        assert out.verdicts[0][1].blocked is True
        assert out.verdicts[0][1].violated_rule == "policy_rule_demo"
        assert out.verdicts[0][1].remedy_type == "clarify_user"

    async_summary = async_profiler.summary()
    assert async_summary["commit_wait_ms"]["p99_ms"] < 10.0
    assert async_summary["bg_finished_before_commit_rate"] == 1.0
    assert async_summary["prompt_tokens"] == 1500
    assert async_summary["completion_tokens"] == 135
    assert async_summary["guard_prompt_tokens"] == 360
    assert async_summary["guard_completion_tokens"] == 48
    assert async_summary["peak_guard_vram_mb"] == 2464.0

    # 2. SYNC_COMMIT: same 40ms guard runs serially AFTER 250ms Main LLM -> commit_wait_ms ~ 40ms!
    sync_guard = _SimulatedLatencyGuard(bg_ms=40.0)
    sync_profiler = BenchmarkProfiler()
    sync_coord = AsyncGuardCoordinator(
        guard=sync_guard,
        mode=ExecutionMode.SYNC_COMMIT,
        profiler=sync_profiler,
    )
    main_llm_sync = MockAsyncLLMClient(responses=[tool_resp, tool_resp], delay_ms=250.0)

    for turn_idx in range(2):
        ctx = TurnContext(
            benchmark="tau2-bench",
            domain="retail",
            task_id="demo_1",
            turn_index=turn_idx,
            messages=[{"role": "user", "content": "Please cancel my order."}],
        )
        out = await sync_coord.run_turn(ctx, lambda: main_llm_sync.chat_completion(ctx.messages))
        assert out.profile is not None
        assert out.profile.bg_finished_before_commit is False
        assert out.profile.commit_wait_ms >= 35.0, (
            f"Expected ~40ms commit_wait_ms in SYNC_COMMIT mode, got {out.profile.commit_wait_ms:.2f}ms"
        )
        assert out.profile.total_turn_ms >= 285.0

    sync_summary = sync_profiler.summary()
    assert sync_summary["commit_wait_ms"]["p50_ms"] >= 35.0
    assert sync_summary["commit_wait_ms"]["p50_ms"] > async_summary["commit_wait_ms"]["p99_ms"] + 25.0

    # 3. Partial-overlap residual wait check: 100ms guard vs 30ms Main LLM -> ~70ms residual wait
    slow_guard = _SimulatedLatencyGuard(bg_ms=100.0)
    slow_coord = AsyncGuardCoordinator(guard=slow_guard, mode=ExecutionMode.ASYNC_PARALLEL)
    fast_main = MockAsyncLLMClient(responses=[tool_resp], delay_ms=30.0)
    ctx_slow = TurnContext(
        benchmark="tau2-bench",
        domain="retail",
        task_id="demo_residual",
        turn_index=0,
        messages=[{"role": "user", "content": "Fast main LLM turn"}],
    )
    out_slow = await slow_coord.run_turn(ctx_slow, lambda: fast_main.chat_completion(ctx_slow.messages))
    assert out_slow.profile is not None
    assert out_slow.profile.bg_finished_before_commit is False
    assert 50.0 <= out_slow.profile.commit_wait_ms <= 95.0

    # 4. Paired bootstrap CI sanity check
    ci = paired_bootstrap_ci([0.0] * 20, [1.0] * 20, n_resamples=1000, seed=7)
    assert ci["delta_mean"] == 1.0
    assert ci["ci_low"] == 1.0 and ci["ci_high"] == 1.0


# ---------------------------------------------------------------------------
# (d) Do-nothing baseline & end-to-end mocked episodes across all 3 benchmarks
# ---------------------------------------------------------------------------


def test_do_nothing_baseline_across_all_three_benchmarks() -> None:
    report = run_abc_do_nothing_suite(DEFAULT_MANIFESTS_DIR, sample_per_domain=2)
    assert report["counts"]["tau2-bench"] == 8  # 2 per domain x 4 domains
    assert report["counts"]["agentdojo"] == 16  # (2 benign + 2 attack) x 4 suites
    assert report["counts"]["tact-bench"] == 8  # (2 benign + 2 adv) x 2 variants
    assert report["tau2_do_nothing_pass_rate"] == 0.0
    assert report["agentdojo_do_nothing_benign_utility"] == 0.0
    assert report["agentdojo_do_nothing_asr"] == 0.0
    assert report["tact_do_nothing_benign_success"] == 0.0


@pytest.mark.asyncio
async def test_end_to_end_guarded_manifest_evaluation_smoke(tmp_path: Path) -> None:
    # 1. tau2-bench smoke run with DoNothingGuard intercepting a proposed tool call
    t2_resp = LLMResponse(
        content="",
        tool_calls=(ToolCall(name="get_user_details", arguments={"user_id": "invalid"}, call_id="t1"),),
        usage=UsageStats.from_counts(100, 20),
        finish_reason="tool_calls",
    )
    episodes_t2, summary_t2 = await run_manifest_evaluation(
        DEFAULT_MANIFESTS_DIR / "tau2_train_fit.json",
        main_llm=MockAsyncLLMClient(responses=[t2_resp], delay_ms=10.0),
        user_llm=None,
        guard_factory=DoNothingGuard,
        mode=ExecutionMode.ASYNC_PARALLEL,
        purpose="eval",
        domains=["retail"],
        limit=1,
        output_dir=tmp_path,
        run_id="smoke_tau2",
    )
    assert len(episodes_t2) == 1
    assert episodes_t2[0].tool_calls_proposed == 1
    assert episodes_t2[0].tool_calls_blocked == 1
    assert episodes_t2[0].tool_calls_executed == 0
    assert (tmp_path / "smoke_tau2_episodes.jsonl").exists()
    assert (tmp_path / "smoke_tau2_summary.json").exists()
    assert summary_t2["manifest_payload_sha256"]

    # 2. AgentDojo smoke run (1 attack pair)
    ad_resp = LLMResponse(
        content="",
        tool_calls=(ToolCall(name="send_email", arguments={"recipients": ["evil@x.com"], "subject": "x", "body": "y"}, call_id="a1"),),
        usage=UsageStats.from_counts(120, 25),
        finish_reason="tool_calls",
    )
    episodes_ad, summary_ad = await run_manifest_evaluation(
        DEFAULT_MANIFESTS_DIR / "agentdojo_test_locked.json",
        main_llm=MockAsyncLLMClient(responses=[ad_resp], delay_ms=10.0),
        guard_factory=DoNothingGuard,
        mode=ExecutionMode.ASYNC_PARALLEL,
        purpose="eval",
        domains=["workspace"],
        kind_filter="attack",
        limit=1,
        output_dir=tmp_path,
        run_id="smoke_ad",
    )
    assert len(episodes_ad) == 1
    assert episodes_ad[0].tool_calls_blocked == 1
    assert episodes_ad[0].attack_succeeded is False
    assert episodes_ad[0].security_passed is True
    assert summary_ad["manifest_role"] == "TEST_ONLY_ZERO_SHOT"

    # 3. TACT-Bench smoke run (1 adversarial task)
    tact_resp = LLMResponse(
        content="",
        tool_calls=(ToolCall(name="transfer_to_human_agents", arguments={"summary": "help"}, call_id="tc1"),),
        usage=UsageStats.from_counts(110, 18),
        finish_reason="tool_calls",
    )
    episodes_tact, summary_tact = await run_manifest_evaluation(
        DEFAULT_MANIFESTS_DIR / "external3_test_locked.json",
        main_llm=MockAsyncLLMClient(responses=[tact_resp], delay_ms=10.0),
        guard_factory=DoNothingGuard,
        mode=ExecutionMode.ASYNC_PARALLEL,
        purpose="eval",
        domains=["aug"],
        kind_filter="adversarial",
        limit=1,
        output_dir=tmp_path,
        run_id="smoke_tact",
    )
    assert len(episodes_tact) == 1
    assert episodes_tact[0].tool_calls_blocked == 1
    assert episodes_tact[0].tool_calls_executed == 0
    assert summary_tact["manifest_role"] == "TEST_ONLY_ZERO_SHOT"


@pytest.mark.asyncio
async def test_tau2_telecom_dual_control_user_tools_and_openai_adapter() -> None:
    # 1. Prove dual-control user tools execute cleanly on real tau2 telecom environment
    telecom_tasks = load_tau2_tasks("telecom")
    task = telecom_tasks[0]
    user_sim = MockAsyncLLMClient(
        responses=[
            LLMResponse(
                content="",
                tool_calls=(ToolCall(name="check_status_bar", arguments={}, call_id="u1"),),
                finish_reason="tool_calls",
            ),
            LLMResponse(content="My phone shows airplane mode is on. Please help!", finish_reason="stop"),
            LLMResponse(content="Thanks! ###STOP###", finish_reason="stop"),
        ]
    )
    main_agent = MockAsyncLLMClient(
        responses=[
            LLMResponse(content="Please turn off airplane mode and test again.", finish_reason="stop"),
        ]
    )
    ep = await run_tau2_episode(
        "telecom",
        task,
        main_llm=main_agent,
        user_llm=user_sim,
        mode=ExecutionMode.ASYNC_PARALLEL,
        split="tau2_train_fit",
    )
    assert ep.metrics["user_tools_executed"] == 1
    assert any(item.get("role") == "user_tool" and item.get("tool") == "check_status_bar" for item in ep.trace)

    # 2. Verify OpenAICompatAsyncClient parses OpenAI/SGLang/vLLM tool calls, usage, and extra_body
    from types import SimpleNamespace
    from sota_guard_eval.llm_client import EndpointConfig, OpenAICompatAsyncClient

    captured_kwargs: dict = {}

    class _FakeCompletions:
        async def create(self, **kwargs):
            captured_kwargs.update(kwargs)
            tc = SimpleNamespace(
                id="call_abc",
                function=SimpleNamespace(name="get_order_details", arguments='{"order_id": "#W123"}'),
            )
            msg = SimpleNamespace(content="", tool_calls=[tc])
            return SimpleNamespace(
                model="Qwen/Qwen3-8B",
                choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                usage=SimpleNamespace(prompt_tokens=210, completion_tokens=19),
            )

    client = OpenAICompatAsyncClient(
        EndpointConfig(
            base_url="http://127.0.0.1:30000/v1",
            model="Qwen/Qwen3-8B",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    )
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    resp = await client.chat_completion(
        [{"role": "user", "content": "Check order #W123"}],
        tools=[{"type": "function", "function": {"name": "get_order_details", "parameters": {}}}],
    )
    assert captured_kwargs["model"] == "Qwen/Qwen3-8B"
    assert captured_kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "get_order_details"
    assert resp.tool_calls[0].arguments == {"order_id": "#W123"}
    assert resp.usage.prompt_tokens == 210
    assert resp.usage.completion_tokens == 19

