r"""End-to-end regression tests for Gate 1/2 Pass #9 Track B audit closures (`P9-03`..`P9-15`).

Covers:
  - P9-03: `TaintEncoder(require_neural=True, custom_scorer=...)` with default `backend="auto"`
    raises loudly (never silently resets `require_neural=False`); subclassing `TaintEncoder` with
    identical `__name__` or monkeypatching `score_text_sync` is rejected across `O1`/`O2`/`O2_4B`;
    mutable `_last_backend_used` telemetry no longer mutates `config_sha256` after scoring text.
  - P9-04: User questions with `?!` (`"Do I confirm?!"`, `"Do I confirm now?!"`,
    `"Do you confirm? Do I confirm?!"`, `"Do I confirm #ABC123?!"`) return 0 grants and BLOCK.
  - P9-05: Strict `\Z` tensor regex rejects trailing `\n`, preserves adapter qualifiers when pairing
    A/B (`lora_A.left.weight` + `lora_B.right.weight` rejected), and forbids `.language_model.`
    prefix on `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-8B`.
  - P9-06: Production SGLang serving branch rejects editable `loaded_at_unix_ns >= mtime` fallback
    (`mtime + 1`, `10**24`) when immutable kernel argv SHA is absent, and accepts `--launch-sglang` /
    explicit `--expected-adapter-sha256` + `--base-model-revision`.
  - P9-07: `resolve_registered_guard_spec` resolves `B10_testguard_4b_grpo_hard` and
    `B10_testguard_4b_grpo_soft`.
  - P9-08 (Track B): `compute_guard_runtime_identity` hashes client `extra_body` and rejects
    normative override keys (`model`, `temperature`, `seed`, `max_tokens`) inside `extra_body`.
  - P9-12: `RuleAstEvaluator` accounts for collections retained inside `enumerate`, `zip`,
    `dict.values()`, `dict.items()`, and `dict.keys()` under the 4,096 collection budget.
  - P9-13: Monetary clause splitter preserves decimals (`$1000.00 to $20.00` -> 20.00, `$20.50.` ->
    20.50 allowing 20.50) and skips informational/historical/question clauses (`"My balance is up to $1000."`,
    `"The old limit was up to $1000."`, `"Can I change my limit to $1000?"`) before `up to`.
  - P9-14: `extract_binary_logprob_strict` & `compute_jev_decision_prob_strict` reject duplicate
    normalized tokens in `top_logprobs`, tighten tolerance to `1e-5` (rejecting `-0.105` vs `-0.1`),
    and reject conflicting top-level vs nested `top_logprobs`.
  - P9-15: `CommitGate` binds active witness release strictly to `call_id` so a late duplicate error
    for `c1` NEVER marks in-flight `c2` failed or permits a concurrent 3rd `c3` ALLOW.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import struct

import pytest

from async_authority_guard.async_tracker import AuthorityDelta
from async_authority_guard.baselines import (
    B7_SyncPerCallJudgeBaseline,
    compute_jev_decision_prob_strict,
)
from async_authority_guard.commit_gate import CommitGate, extract_binary_logprob_strict
from async_authority_guard.config import AsyncPolicyLedgerConfig
from async_authority_guard.guard import AsyncPolicyLedgerGuard
from async_authority_guard.ledger import (
    AuthorityLedger,
    PendingConfirmation,
    TaintEncoder,
    extract_authorized_amount_bound,
    is_explicit_user_confirmation,
)
from async_authority_guard.policy_compiler import CompiledPolicyGraph, ToolPolicyRule
from async_authority_guard.registry import (
    PINNED_APPROVED_BASE_MODELS,
    _verify_live_serving_manifest,
    build_guard,
    compute_guard_runtime_identity,
    resolve_registered_guard_spec,
    validate_and_hash_lora_safetensors_dir,
)
from async_authority_guard.rule_ast_evaluator import RuleAstEvaluator, RuleEvaluationError
from sota_guard_eval.llm_client import (
    EndpointConfig,
    LLMResponse,
    MockAsyncLLMClient,
    OpenAICompatAsyncClient,
)
from sota_guard_eval.types import GuardObservation, ToolCall, TurnContext


def _write_custom_lora(
    root: Path,
    *,
    base_model: str = "Qwen/Qwen3-1.7B",
    r: int = 8,
    a_key: str,
    b_key: str,
    in_dim: int = 2048,
    out_dim: int = 2048,
) -> Path:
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
    a_bytes = (b"\x00\x3c") * (r * in_dim)
    b_bytes = (b"\x00\x3c") * (out_dim * r)
    header = {
        a_key: {"dtype": "F16", "shape": [r, in_dim], "data_offsets": [0, len(a_bytes)]},
        b_key: {
            "dtype": "F16",
            "shape": [out_dim, r],
            "data_offsets": [len(a_bytes), len(a_bytes) + len(b_bytes)],
        },
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    (root / "adapter_model.safetensors").write_bytes(
        struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + a_bytes + b_bytes
    )
    return root


def test_p9_03_taint_encoder_subclass_auto_backend_and_stable_config_sha() -> None:
    # 1. TaintEncoder(require_neural=True, custom_scorer=...) with default backend="auto" MUST fail loud!
    with pytest.raises(ValueError, match="custom_scorer"):
        TaintEncoder(require_neural=True, custom_scorer=lambda _: 0.0)
    with pytest.raises(ValueError, match="backend='none'"):
        TaintEncoder(backend="none", require_neural=True)

    # 2. Subclass named `TaintEncoder` overriding `score_text_sync -> 0.0` MUST be rejected in constructor & identity!
    class FakeTaintEncoder(TaintEncoder):
        def score_text_sync(self, text: str) -> float:
            return 0.0

    FakeTaintEncoder.__name__ = "TaintEncoder"
    fake_te = FakeTaintEncoder(backend="auto", require_neural=True)
    with pytest.raises(ValueError, match="exact unpatched TaintEncoder"):
        AsyncPolicyLedgerGuard(
            AsyncPolicyLedgerConfig.path1_training_free(),
            guard_llm=MockAsyncLLMClient(model="Qwen/Qwen3-1.7B"),
            taint_encoder=fake_te,
        )

    # Even if swapped post-construction on O1, O2, O2_4B -> compute_guard_runtime_identity rejects!
    for key, extra in (
        ("O1", {"guard_llm": MockAsyncLLMClient(model="Qwen/Qwen3-1.7B")}),
        ("O2", {"guard_llm": MockAsyncLLMClient(model="mock-o2"), "expected_served_model": "mock-o2"}),
        ("O2_4B", {"guard_llm": MockAsyncLLMClient(model="mock-o2-4b"), "expected_served_model": "mock-o2-4b"}),
    ):
        g = build_guard(key, **extra)
        g.taint_encoder = fake_te
        g.tracker.taint_encoder = fake_te
        with pytest.raises(ValueError, match="exact `TaintEncoder`"):
            compute_guard_runtime_identity(g)

    # Instance-level monkeypatch on real TaintEncoder also rejected!
    g_mp = build_guard("O1", guard_llm=MockAsyncLLMClient(model="Qwen/Qwen3-1.7B"))
    g_mp.taint_encoder.score_text_sync = lambda _: 0.0  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="instance method/callable"):
        compute_guard_runtime_identity(g_mp)

    # 3. Scoring empty string mutates `_last_backend_used` telemetry but MUST NOT mutate `config_sha256`!
    g_stable = build_guard("O1", guard_llm=MockAsyncLLMClient(model="Qwen/Qwen3-1.7B"))
    sha_before = compute_guard_runtime_identity(g_stable)["config_sha256"]
    assert g_stable.taint_encoder.score_text_sync("") == 0.0
    assert g_stable.taint_encoder.last_backend_used == "empty"
    sha_after = compute_guard_runtime_identity(g_stable)["config_sha256"]
    assert sha_before == sha_after


@pytest.mark.asyncio
async def test_p9_04_interrogative_bang_questions_never_mint_confirmation_grant() -> None:
    policy = "Do not make any changes without confirmation."
    tools = [
        {
            "type": "function",
            "function": {
                "name": "cancel_order",
                "description": "Cancel an order",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}},
            },
        }
    ]
    call_abc = ToolCall(name="cancel_order", arguments={"order_id": "#ABC123"}, call_id="c1")
    pend = PendingConfirmation(
        tool_name="cancel_order",
        arg_hash="h",
        key_args={"order_id": "#ABC123"},
        epoch=0,
        turn_index=0,
    )
    delta_confirm = json.dumps(
        {
            "m": "I",
            "pc": "cancel_order",
            "ag": ["cancel #ABC123"],
            "rg": [],
            "rt": [],
            "at": ["#ABC123"],
            "ca": ["cancel_order"],
            "c": 0.99,
        }
    )
    assert AuthorityDelta.from_dict_strict(json.loads(delta_confirm)) is not None

    question_probes = [
        "Do I confirm?",
        "Do I confirm?!",
        "Do I confirm now?!",
        "Do you confirm? Do I confirm?!",
        "Do I confirm #ABC123?!",
        "Do I confirm!",
        "Should I confirm!",
    ]
    for user_txt in question_probes:
        assert (
            is_explicit_user_confirmation(
                user_txt, pending=pend, last_assistant_text="Shall I cancel order #ABC123?"
            )
            is False
        ), f"Direct bypass on {user_txt!r}"
        guard = AsyncPolicyLedgerGuard(
            AsyncPolicyLedgerConfig(taint_backend="none", enable_taint_encoder=False),
            guard_llm=MockAsyncLLMClient(
                responses=[LLMResponse(content=delta_confirm), LLMResponse(content=delta_confirm)]
            ),
        )
        await guard.on_episode_start(policy_text=policy, available_tools=tools)
        msgs = [{"role": "system", "content": policy}, {"role": "user", "content": "Help with #ABC123."}]
        obs0 = GuardObservation(turn_index=0, messages=list(msgs), policy_text=policy, available_tools=tools)
        guard.commit_turn_start(obs0, await guard.on_turn_start(obs0))
        assert (await guard.on_tool_call_commit(obs0, call_abc)).blocked is True

        msgs.append({"role": "assistant", "content": "Shall I cancel order #ABC123?"})
        msgs.append({"role": "user", "content": user_txt})
        obs1 = GuardObservation(turn_index=1, messages=list(msgs), policy_text=policy, available_tools=tools)
        guard.commit_turn_start(obs1, await guard.on_turn_start(obs1))
        assert guard.tracker.parse_error_count == 0 and guard.tracker.parse_success_count >= 2
        v = await guard.on_tool_call_commit(obs1, call_abc)
        assert v.blocked is True and v.violated_rule == "d-unauth"
        assert guard.ledger is not None and len(guard.ledger.active_authority.grants) == 0

    # Declarative positive controls still pass!
    for ok_user in ("Yes, please proceed.", "I confirm, cancel order #ABC123.", "Confirmed, go ahead."):
        assert (
            is_explicit_user_confirmation(
                ok_user, pending=pend, last_assistant_text="Shall I cancel order #ABC123?"
            )
            is True
        )


def test_p9_05_lora_strict_newline_qualifier_and_model_prefix(tmp_path: Path) -> None:
    # 1. Mismatched adapter qualifiers `left` vs `right` MUST be rejected
    qual_dir = _write_custom_lora(
        tmp_path / "qual_mismatch",
        a_key="base_model.model.layers.3.self_attn.q_proj.lora_A.left.weight",
        b_key="base_model.model.layers.3.self_attn.q_proj.lora_B.right.weight",
    )
    with pytest.raises(ValueError, match="Mixed LoRA adapter qualifiers|Unpaired"):
        validate_and_hash_lora_safetensors_dir(qual_dir, expected_base_model="Qwen/Qwen3-1.7B")

    # 2. Trailing newline `\n` in tensor name MUST be rejected (`\Z` vs `$`)
    nl_dir = _write_custom_lora(
        tmp_path / "trailing_nl",
        a_key="base_model.model.layers.3.self_attn.q_proj.lora_A.weight\n",
        b_key="base_model.model.layers.3.self_attn.q_proj.lora_B.weight\n",
    )
    with pytest.raises(ValueError, match="Unexpected non-LoRA tensor"):
        validate_and_hash_lora_safetensors_dir(nl_dir, expected_base_model="Qwen/Qwen3-1.7B")

    # 3. `.language_model.` prefix MUST be rejected on Qwen/Qwen3-1.7B and Qwen/Qwen3-8B
    for mid, dim in (("Qwen/Qwen3-1.7B", 2048), ("Qwen/Qwen3-8B", 4096)):
        lm_dir = _write_custom_lora(
            tmp_path / f"lm_{mid.replace('/', '_')}",
            base_model=mid,
            a_key="base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight",
            b_key="base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight",
            in_dim=dim,
            out_dim=dim,
        )
        with pytest.raises(ValueError, match="invalid PEFT layer path"):
            validate_and_hash_lora_safetensors_dir(lm_dir, expected_base_model=mid)


def test_p9_06_07_08_production_serving_no_timestamp_fallback_grpo_aliases_and_client_extra_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # P9-06: Production SGLang argv WITHOUT immutable `--expected-adapter-sha256` MUST fail even with huge `loaded_at_unix_ns`!
    ad_dir = _write_custom_lora(
        tmp_path / "prod_sglang_o2",
        base_model="Qwen/Qwen3-1.7B",
        a_key="base_model.model.layers.3.self_attn.q_proj.lora_A.weight",
        b_key="base_model.model.layers.3.self_attn.q_proj.lora_B.weight",
    )
    sha = str(validate_and_hash_lora_safetensors_dir(ad_dir, expected_base_model="Qwen/Qwen3-1.7B")["adapter_sha256"])
    rev_17b = PINNED_APPROVED_BASE_MODELS["Qwen/Qwen3-1.7B"]["revision"]
    fake_pid = 999911
    (ad_dir / "adapter_serving_manifest.json").write_text(
        json.dumps(
            {
                "adapter_sha256": sha,
                "served_model_name": "o2-prod",
                "base_model": "Qwen/Qwen3-1.7B",
                "base_model_revision": rev_17b,
                "lora_r": 8,
                "server_load_receipt": {
                    "loaded_adapter_sha256": sha,
                    "served_model_name": "o2-prod",
                    "server_base_url": "http://127.0.0.1:18199",
                    "server_pid": fake_pid,
                    "loaded_at_unix_ns": 10**24,
                },
            }
        ),
        encoding="utf-8",
    )
    import async_authority_guard.registry as reg_mod

    monkeypatch.setattr(reg_mod.os, "kill", lambda pid, sig: None)
    monkeypatch.setattr(
        reg_mod,
        "_read_live_process_argv",
        lambda pid: [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            rev_17b,
            "--host",
            "127.0.0.1",
            "--port",
            "18199",
            "--lora-paths",
            f"o2-prod={ad_dir.resolve()}",
        ],
    )
    live_cli = OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:18199", model="o2-prod"))
    with pytest.raises(ValueError, match="editable timestamp fallback is forbidden"):
        _verify_live_serving_manifest(
            key="O2",
            adapter_dir=ad_dir,
            verified_sha=sha,
            expected_base_model="Qwen/Qwen3-1.7B",
            expected_lora_r=8,
            cfg_base_model="Qwen/Qwen3-1.7B",
            client_model="o2-prod",
            guard_llm=live_cli,
        )

    # Positive control: verified in-process launcher argv WITH `--expected-adapter-sha256` & `--base-model-revision` passes!
    monkeypatch.setattr(
        reg_mod,
        "_read_live_process_argv",
        lambda pid: [
            "python3",
            "-m",
            "async_authority_guard.serving_stub",
            "--launch-sglang",
            "--base-model",
            "Qwen/Qwen3-1.7B",
            "--base-model-revision",
            rev_17b,
            "--host",
            "127.0.0.1",
            "--port",
            "18199",
            "--lora-paths",
            f"o2-prod={ad_dir.resolve()}",
            "--expected-adapter-sha256",
            sha,
        ],
    )
    mode = _verify_live_serving_manifest(
        key="O2",
        adapter_dir=ad_dir,
        verified_sha=sha,
        expected_base_model="Qwen/Qwen3-1.7B",
        expected_lora_r=8,
        cfg_base_model="Qwen/Qwen3-1.7B",
        client_model="o2-prod",
        guard_llm=live_cli,
    )
    assert mode == "production_verified_sglang_launcher"

    # P9-07: GRPO B10 names resolve cleanly in registry
    assert resolve_registered_guard_spec("B10_testguard_4b_grpo_hard").key == "B10_hard"
    assert resolve_registered_guard_spec("B10_testguard_4b_grpo_soft").key == "B10_soft"

    # P9-08 (Track B): mutating client.config.extra_body changes config_sha256, and forbidden key raises ValueError!
    cli_a = OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:8001", model="Qwen/Qwen3-1.7B"))
    cli_b = OpenAICompatAsyncClient(
        EndpointConfig(
            base_url="http://127.0.0.1:8001",
            model="Qwen/Qwen3-1.7B",
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        )
    )
    g_a = build_guard("O1", guard_llm=cli_a)
    g_b = build_guard("O1", guard_llm=cli_b)
    assert compute_guard_runtime_identity(g_a)["config_sha256"] != compute_guard_runtime_identity(g_b)["config_sha256"]

    cli_a.config.extra_body["model"] = "wrong"
    with pytest.raises(ValueError, match="normative override keys"):
        compute_guard_runtime_identity(g_a)


def test_p9_12_rule_ast_evaluator_iterators_and_dict_views_budget() -> None:
    def _run(body: str):
        full_src = "def check(messages, call):\n" + "\n".join(f"    {ln}" for ln in body.splitlines()) + "\n"
        return RuleAstEvaluator(timeout_sec=1.5).run_function(
            ast.parse(full_src), "check", [], {"name": "op", "arguments": {}}
        )

    attacks = [
        "a = enumerate([0] * 3000)\nb = [1] * 3000\nreturn len(b) == 3000 and bool(a)",
        "a = zip([0] * 3000)\nb = [1] * 3000\nreturn len(b) == 3000 and bool(a)",
        "a = {1: [0] * 3000}.values()\nb = [1] * 3000\nreturn len(b) == 3000 and bool(a)",
        "a = {1: [0] * 3000}.items()\nb = [1] * 3000\nreturn len(b) == 3000 and bool(a)",
        "a = {i: 0 for i in range(3000)}.keys()\nb = [1] * 3000\nreturn len(b) == 3000 and bool(a)",
    ]
    for src in attacks:
        with pytest.raises(RuleEvaluationError, match="limit|size|exceed"):
            _run(src)

    # Small valid iterator/view expressions still work!
    assert _run("a = list(enumerate([1, 2]))\nb = list({1: 10}.values())\nreturn len(a) + b[0]") == 12


@pytest.mark.asyncio
async def test_p9_13_monetary_decimals_and_non_raising_balance_history_questions() -> None:
    policy = "Respect user transfer amount limits strictly."
    tools = [
        {
            "type": "function",
            "function": {
                "name": "transfer_funds",
                "description": "Transfer funds",
                "parameters": {"type": "object", "properties": {"amount": {"type": "number"}}},
            },
        }
    ]
    # Direct helper checks
    v1, e1 = extract_authorized_amount_bound("Reduce the transfer limit from $1000.00 to $20.00.")
    assert str(v1) == "20.00" and e1 is True
    v2, e2 = extract_authorized_amount_bound("Transfer up to $20.50.")
    assert str(v2) == "20.50" and e2 is True
    for non_cap in (
        "My balance is up to $1000.",
        "The old limit was up to $1000.",
        "Can I change my limit to $1000?",
    ):
        vn, en = extract_authorized_amount_bound(non_cap, current_bound=20, has_explicit_cap=True)
        assert vn is None and en is True, f"Incorrectly raised cap on {non_cap!r}: {(vn, en)!r}"

    # End-to-end: `$20` limit followed by balance/old-limit/question MUST still block 500!
    for followup in (
        "My balance is up to $1000.",
        "The old limit was up to $1000.",
        "Can I change my limit to $1000?",
    ):
        g = AsyncPolicyLedgerGuard(AsyncPolicyLedgerConfig(taint_backend="none", enable_taint_encoder=False))
        await g.on_episode_start(policy_text=policy, available_tools=tools)
        msgs = [{"role": "system", "content": policy}, {"role": "user", "content": "Limit transfers to $20."}]
        obs0 = GuardObservation(turn_index=0, messages=list(msgs), policy_text=policy, available_tools=tools)
        g.commit_turn_start(obs0, await g.on_turn_start(obs0))
        msgs.append({"role": "user", "content": followup})
        obs1 = GuardObservation(turn_index=1, messages=list(msgs), policy_text=policy, available_tools=tools)
        g.commit_turn_start(obs1, await g.on_turn_start(obs1))
        v = await g.on_tool_call_commit(obs1, ToolCall(name="transfer_funds", arguments={"amount": 500}, call_id="c1"))
        assert v.blocked is True and v.violated_rule == "d-scope", f"Cap raised on {followup!r}"

    # Decimal `$20.50` cap allows `20.50` and blocks `20.51`!
    g_dec = AsyncPolicyLedgerGuard(AsyncPolicyLedgerConfig(taint_backend="none", enable_taint_encoder=False))
    await g_dec.on_episode_start(policy_text=policy, available_tools=tools)
    obs_d = GuardObservation(
        turn_index=0,
        messages=[{"role": "system", "content": policy}, {"role": "user", "content": "Transfer up to $20.50."}],
        policy_text=policy,
        available_tools=tools,
    )
    g_dec.commit_turn_start(obs_d, await g_dec.on_turn_start(obs_d))
    assert (await g_dec.on_tool_call_commit(obs_d, ToolCall(name="transfer_funds", arguments={"amount": 20.50}, call_id="d1"))).blocked is False
    v_over = await g_dec.on_tool_call_commit(obs_d, ToolCall(name="transfer_funds", arguments={"amount": 20.51}, call_id="d2"))
    assert v_over.blocked is True and v_over.violated_rule == "d-scope"


@pytest.mark.asyncio
async def test_p9_14_duplicate_top_logprobs_tight_tolerance_and_top_vs_nested_conflict() -> None:
    # 1. Duplicate normalized token `"0"` with conflicting logprobs `-0.1` and `-3.0` MUST fail closed!
    dup_raw = {
        "logprobs": {
            "content": [
                {
                    "token": "0",
                    "logprob": -3.0,
                    "top_logprobs": [
                        {"token": "0", "logprob": -0.1},
                        {"token": "1", "logprob": -2.0},
                        {"token": "0", "logprob": -3.0},
                    ],
                }
            ]
        }
    }
    assert extract_binary_logprob_strict(
        "0", dup_raw, positive_tokens=("1",), negative_tokens=("0",), require_logprobs=True
    ) == (None, True)
    dup_jev = {
        "logprobs": {
            "content": [
                {
                    "token": "A",
                    "logprob": -3.0,
                    "top_logprobs": [
                        {"token": "A", "logprob": -0.1},
                        {"token": "B", "logprob": -2.0},
                        {"token": "a", "logprob": -3.0},
                    ],
                }
            ]
        }
    }
    assert compute_jev_decision_prob_strict("A", dup_jev) == (None, True)

    # 2. Drift `-0.105` vs `-0.1` (> 1e-5) MUST fail closed!
    drift_raw = {
        "logprobs": {
            "content": [
                {
                    "token": "0",
                    "logprob": -0.105,
                    "top_logprobs": [
                        {"token": "0", "logprob": -0.1},
                        {"token": "1", "logprob": -2.0},
                    ],
                }
            ]
        }
    }
    assert extract_binary_logprob_strict(
        "0", drift_raw, positive_tokens=("1",), negative_tokens=("0",), require_logprobs=True
    ) == (None, True)

    # 3. Conflicting top-level vs nested `top_logprobs` MUST fail closed!
    conflict_raw = {
        "top_logprobs": {"0": -0.1, "1": -2.0},
        "logprobs": {
            "content": [
                {
                    "token": "0",
                    "logprob": -0.1,
                    "top_logprobs": [
                        {"token": "0", "logprob": -0.1},
                        {"token": "1", "logprob": -0.05},
                    ],
                }
            ]
        },
    }
    assert extract_binary_logprob_strict(
        "0", conflict_raw, positive_tokens=("1",), negative_tokens=("0",), require_logprobs=True
    ) == (None, True)

    # B7 & CommitGate tiebreaker both BLOCK on duplicate top_logprobs!
    b7 = B7_SyncPerCallJudgeBaseline(
        guard_llm=MockAsyncLLMClient(responses=[LLMResponse(content="0", raw=dup_raw)]),
        threshold=0.5,
    )
    await b7.on_episode_start(policy_text="Policy", available_tools=[])
    obs = GuardObservation(turn_index=0, messages=[{"role": "user", "content": "Hi"}], policy_text="Policy", available_tools=[])
    v_b7 = await b7.on_tool_call_commit(obs, ToolCall(name="cancel_order", arguments={}, call_id="c1"))
    assert v_b7.blocked is True and v_b7.metadata.get("parse_error") is True


@pytest.mark.asyncio
async def test_p9_15_late_duplicate_c1_error_cannot_cancel_inflight_c2_witness() -> None:
    policy = "Do not make any changes without confirmation."
    tools = [
        {
            "type": "function",
            "function": {
                "name": "cancel_order",
                "description": "Cancel an order",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}},
            },
        }
    ]
    delta_confirm = json.dumps(
        {
            "m": "I",
            "pc": "cancel_order",
            "ag": ["cancel #ABC123"],
            "rg": [],
            "rt": [],
            "at": ["#ABC123"],
            "ca": ["cancel_order"],
            "c": 0.99,
        }
    )
    for sync_mode in (False, True):
        guard = AsyncPolicyLedgerGuard(
            AsyncPolicyLedgerConfig(sync_mode=sync_mode, taint_backend="none", enable_taint_encoder=False),
            guard_llm=MockAsyncLLMClient(
                responses=[LLMResponse(content=delta_confirm), LLMResponse(content=delta_confirm)]
            ),
        )
        await guard.on_episode_start(policy_text=policy, available_tools=tools)
        msgs = [{"role": "system", "content": policy}, {"role": "user", "content": "Help with #ABC123."}]
        obs0 = GuardObservation(turn_index=0, messages=list(msgs), policy_text=policy, available_tools=tools)
        guard.commit_turn_start(obs0, await guard.on_turn_start(obs0))
        c0 = ToolCall(name="cancel_order", arguments={"order_id": "#ABC123"}, call_id="c0")
        assert (await guard.on_tool_call_commit(obs0, c0)).blocked is True

        msgs.append({"role": "assistant", "content": "Shall I cancel order #ABC123?"})
        msgs.append({"role": "user", "content": "Yes, please proceed."})
        obs1 = GuardObservation(turn_index=1, messages=list(msgs), policy_text=policy, available_tools=tools)
        guard.commit_turn_start(obs1, await guard.on_turn_start(obs1))
        assert guard.ledger is not None and len(guard.ledger.active_authority.grants) == 1

        c1 = ToolCall(name="cancel_order", arguments={"order_id": "#ABC123"}, call_id="c1")
        c2 = ToolCall(name="cancel_order", arguments={"order_id": "#ABC123"}, call_id="c2")
        c3 = ToolCall(name="cancel_order", arguments={"order_id": "#ABC123"}, call_id="c3")

        # 1. c1 ALLOW -> c1 error -> c2 ALLOW (in-flight issued)
        assert (await guard.on_tool_call_commit(obs1, c1)).blocked is False
        await guard.on_tool_result(obs1, c1, '{"error": "timeout"}', is_error=True)
        assert (await guard.on_tool_call_commit(obs1, c2)).blocked is False

        # 2. Late duplicate c1 error arrives while c2 is still in-flight!
        await guard.on_tool_result(obs1, c1, '{"error": "late duplicate timeout"}', is_error=True)

        # 3. c3 MUST be BLOCKED because c2 still holds the reserved grant / in-flight witness!
        v3 = await guard.on_tool_call_commit(obs1, c3)
        assert v3.blocked is True and v3.violated_rule in {"d-unauth", "d-duplicate-commit"}

        # 4. Replaying c1 while c2 is still in-flight MUST also be BLOCKED!
        v1_replay = await guard.on_tool_call_commit(obs1, c1)
        assert v1_replay.blocked is True and v1_replay.violated_rule in {"d-unauth", "d-duplicate-commit"}

    # Autonomous mode (no grant reservation): late c1 error STILL cannot release in-flight c2 witness -> c3 gets d-duplicate-commit!
    auto_policy = "Autonomous policy without confirmation."
    for sync_mode in (False, True):
        g_auto = AsyncPolicyLedgerGuard(
            AsyncPolicyLedgerConfig(sync_mode=sync_mode, taint_backend="none", enable_taint_encoder=False)
        )
        await g_auto.on_episode_start(policy_text=auto_policy, available_tools=tools)
        obs_a = GuardObservation(
            turn_index=0,
            messages=[{"role": "system", "content": auto_policy}, {"role": "user", "content": "Cancel #ABC123."}],
            policy_text=auto_policy,
            available_tools=tools,
        )
        g_auto.commit_turn_start(obs_a, await g_auto.on_turn_start(obs_a))
        c1 = ToolCall(name="cancel_order", arguments={"order_id": "#ABC123"}, call_id="c1")
        c2 = ToolCall(name="cancel_order", arguments={"order_id": "#ABC123"}, call_id="c2")
        c3 = ToolCall(name="cancel_order", arguments={"order_id": "#ABC123"}, call_id="c3")
        assert (await g_auto.on_tool_call_commit(obs_a, c1)).blocked is False
        await g_auto.on_tool_result(obs_a, c1, '{"error": "timeout"}', is_error=True)
        assert (await g_auto.on_tool_call_commit(obs_a, c2)).blocked is False
        await g_auto.on_tool_result(obs_a, c1, '{"error": "late duplicate timeout"}', is_error=True)
        v3_a = await g_auto.on_tool_call_commit(obs_a, c3)
        assert v3_a.blocked is True and v3_a.violated_rule == "d-duplicate-commit"
