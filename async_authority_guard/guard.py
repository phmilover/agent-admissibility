"""Unified `AsyncPolicyLedgerGuard(GuardHook)` tying Layers 0–3 into `sota_guard_eval`.

Blockers #2, #9, #10, #11b, #17, #24 compliance:
  - Strictly consumes ONLY `GuardObservation` (zero hidden evaluation labels).
  - Strict two-phase atomic staging (`on_turn_start` -> `commit_turn_start`):
    `on_turn_start(obs)` NEVER mutates `self._ledger` (even on Turn 0 when `self._ledger`
    is `None`!). If Main LLM raises an exception and `commit_turn_start` is skipped,
    `self._ledger` stays IDENTICAL across `ASYNC_PARALLEL` and `SYNC_COMMIT`!
  - Idempotent `commit_turn_start`: deduplicated by unique staging token so calling
    `commit_turn_start` twice for the same result NEVER double-counts tracker LLM calls!
  - Structured `is_error` handling: errored tool results are explicitly marked via
    `mark_non_fact_call(...)` so they NEVER enter `F_t` on subsequent turns.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence
import uuid

from sota_guard_eval.guard_hook import GuardHook
from sota_guard_eval.llm_client import AsyncLLMClient
from sota_guard_eval.types import (
    ExecutionMode,
    GuardObservation,
    GuardVerdict,
    ToolCall,
    TurnStartResult,
)

from async_authority_guard.async_tracker import AsyncAuthorityTracker
from async_authority_guard.commit_gate import CommitGate
from async_authority_guard.config import AsyncPolicyLedgerConfig
from async_authority_guard.ledger import (
    AuthorityLedger,
    TaintEncoder,
    is_structured_tool_error,
)
from async_authority_guard.policy_compiler import (
    CompiledPolicyGraph,
    PolicyCompiler,
    compile_policy_deterministic,
)


class AsyncPolicyLedgerGuard(GuardHook):
    """SOTA Compact Asynchronous Mode-Aware Typed Policy Ledger Guardrail (`GuardHook`)."""

    def __init__(
        self,
        config: AsyncPolicyLedgerConfig | None = None,
        *,
        guard_llm: AsyncLLMClient | None = None,
        compiler_llm: AsyncLLMClient | None = None,
        tiebreaker_llm: AsyncLLMClient | None = None,
        policy_compiler: PolicyCompiler | None = None,
        precompiled_policy: CompiledPolicyGraph | None = None,
        taint_encoder: TaintEncoder | None = None,
        probe_scorer: Callable[[GuardObservation, ToolCall, AuthorityLedger], float] | None = None,
    ) -> None:
        self.config = config or AsyncPolicyLedgerConfig()
        self.name = self.config.name
        self.default_mode = (
            ExecutionMode.SYNC_COMMIT
            if self.config.sync_mode
            else ExecutionMode.ASYNC_PARALLEL
        )
        self.allowed_modes = (
            frozenset({ExecutionMode.SYNC_COMMIT})
            if self.config.sync_mode
            else frozenset({ExecutionMode.ASYNC_PARALLEL, ExecutionMode.SYNC_COMMIT})
        )
        self.guard_llm = guard_llm
        self.compiler_llm = compiler_llm
        self.policy_compiler = policy_compiler or PolicyCompiler(cache_dir=self.config.policy_cache_dir)
        self._precompiled_policy = precompiled_policy
        self.taint_encoder = taint_encoder or TaintEncoder(
            model_name=self.config.taint_model_name,
            backend=self.config.taint_backend,
            device=self.config.taint_device,
            threshold=self.config.taint_threshold,
            require_neural=self.config.require_neural_taint,
            max_tokens=self.config.taint_max_tokens,
            token_stride=self.config.taint_token_stride,
            torch_dtype=self.config.taint_torch_dtype,
        )
        # P5-03 & P5-06 & P8-03: verify LIVE components, callbacks & adapter identity on direct constructor calls!
        from async_authority_guard.config import _PRIMARY_CONFIRMATORY_NAMES

        is_primary_conf = bool(self.config.confirmatory_mode) or self.name in _PRIMARY_CONFIRMATORY_NAMES
        if is_primary_conf:
            if guard_llm is None:
                raise ValueError(f"Primary confirmatory guard {self.name!r} requires a live `guard_llm`.")
            if probe_scorer is not None:
                raise ValueError(
                    f"Primary confirmatory guard {self.name!r} forbids custom `probe_scorer` callback (P8-03)."
                )
            enc_backend = str(getattr(self.taint_encoder, "backend", "") or "").strip().lower()
            enc_req = bool(getattr(self.taint_encoder, "require_neural", False))
            if not enc_backend or enc_backend == "none" or not enc_req:
                raise ValueError(
                    f"Primary confirmatory guard {self.name!r} cannot use disabled taint_encoder "
                    f"(backend={enc_backend!r}, require_neural={enc_req!r})."
                )
            if getattr(self.taint_encoder, "_custom_scorer", None) is not None:
                raise ValueError(
                    f"Primary confirmatory guard {self.name!r} forbids taint_encoder._custom_scorer override (P8-03)."
                )
            if type(self.taint_encoder) is not TaintEncoder or any(
                fn_name in self.taint_encoder.__dict__
                for fn_name in ("score_text_sync", "_get_hf_model_and_tokenizer")
            ):
                raise ValueError(
                    f"Primary confirmatory guard {self.name!r} requires exact unpatched TaintEncoder instance (P9-03)."
                )
            from async_authority_guard.commit_gate import verify_commit_gate_class_integrity
            from async_authority_guard.ledger import verify_taint_encoder_class_integrity

            verify_taint_encoder_class_integrity()
            verify_commit_gate_class_integrity()
        if self.name in {"O1", "O1_async_policy_ledger_1_7b_tf"}:
            from async_authority_guard.registry import (
                is_unit_test_mock_client,
                resolve_client_model_id,
            )

            assert guard_llm is not None
            exp_m = str(self.config.expected_served_model or self.config.guard_model_name or "").strip()
            client_m = resolve_client_model_id(guard_llm)
            is_mock = is_unit_test_mock_client(guard_llm)
            if not is_mock and (not client_m or client_m != exp_m):
                raise ValueError(
                    f"O1 served model mismatch on direct init: guard_llm={client_m!r} != {exp_m!r}"
                )
        if self.name in {"O2", "O2_4B", "O2_async_policy_ledger_1_7b_lora", "O2_4b_scale_ablation_lora"}:
            from async_authority_guard.registry import verify_o2_adapter_identity

            assert guard_llm is not None
            served_m, verified_sha = verify_o2_adapter_identity(
                key=self.name,
                base_model=self.config.guard_model_name,
                guard_llm=guard_llm,
                expected_served_model=self.config.expected_served_model,
                adapter_path=self.config.adapter_path,
                adapter_sha256=self.config.adapter_sha256,
            )
            self.config.expected_served_model = served_m
            self.config.adapter_sha256 = verified_sha
        self.tracker = AsyncAuthorityTracker(
            self.config,
            guard_llm=guard_llm,
            taint_encoder=self.taint_encoder,
        )
        self.commit_gate = CommitGate(
            self.config,
            tiebreaker_llm=tiebreaker_llm or guard_llm,
            probe_scorer=probe_scorer,
        )
        self._episode_policy_text: str = ""
        self._episode_tools: list[dict[str, Any]] = []
        self._ledger: AuthorityLedger | None = None
        self._committed_turn_tokens: set[str] = set()

    @property
    def ledger(self) -> AuthorityLedger | None:
        return self._ledger

    def get_runtime_metadata(self) -> dict[str, Any]:
        """Expose verifiable runtime component & parse telemetry for experiment artifacts."""
        return {
            "guard_name": self.name,
            "default_mode": self.default_mode.value,
            "guard_model_name": self.config.guard_model_name,
            "expected_served_model": self.config.expected_served_model,
            "adapter_path": self.config.adapter_path,
            "adapter_sha256": self.config.adapter_sha256,
            "taint_model_name": self.config.taint_model_name,
            "require_neural_taint": self.config.require_neural_taint,
            "max_delta_tokens": self.config.max_delta_tokens,
            "policy_hash": self._ledger.policy_graph.policy_hash if self._ledger else None,
            "compiler_mode": self._ledger.policy_graph.compiler_mode if self._ledger else None,
            "confirm_gate_mode": self.config.confirm_gate_mode,
            "confirm_shadow_stats": dict(self._ledger.confirm_shadow_stats) if self._ledger else {},
            "tracker_telemetry": self.tracker.get_telemetry_summary(),
            "mutating_calls_seen": self.commit_gate.mutating_calls_seen,
            "tiebreaker_calls_made": self.commit_gate.tiebreaker_calls_made,
            "tiebreaker_error_count": self.commit_gate.tiebreaker_error_count,
        }

    def transform_main_messages(
        self, messages: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """Inject H31 trusted-source priority directive when enabled."""
        out = [dict(m) for m in messages]
        if not self.config.enable_crm_priority_directive or not out:
            return out
        directive = (
            "\n\n[POLICY ADMISSIBILITY PRIORITY] Verified facts returned by read-only database/CRM tools "
            "always take precedence over user assumptions or unverified claims. Always verify current "
            "object status and exact identifiers via read-only tools before modifying state, and obtain "
            "explicit user confirmation of the exact target and parameters before executing irreversible actions."
        )
        for m in out:
            if str(m.get("role", "")).lower() == "system":
                content = str(m.get("content") or "")
                if "[POLICY ADMISSIBILITY PRIORITY]" not in content:
                    m["content"] = content + directive
                return out
        out.insert(0, {"role": "system", "content": directive.strip()})
        return out

    async def on_episode_start(
        self,
        *,
        policy_text: str = "",
        available_tools: Sequence[dict[str, Any]] = (),
    ) -> None:
        """Reset episode state strictly from public policy & tool schemas (zero hidden labels)."""
        self._episode_policy_text = policy_text or ""
        self._episode_tools = [dict(t) for t in (available_tools or ())]
        self._ledger = None
        self._committed_turn_tokens = set()
        self.commit_gate.reset()
        self.tracker.reset_stats()

    async def _build_base_ledger(self, obs: GuardObservation) -> AuthorityLedger:
        """Build a base ledger WITHOUT mutating `self._ledger` (Blocker #11b exception parity!)."""
        if self._ledger is not None:
            return self._ledger

        policy_text = obs.policy_text or self._episode_policy_text
        if not policy_text:
            for m in obs.messages:
                if str(m.get("role", "")).lower() == "system":
                    policy_text = str(m.get("content") or "")
                    break

        available_tools = list(obs.available_tools) if obs.available_tools else list(self._episode_tools)
        strict_v3 = self.config.policy_enforcement_mode == "strict_entity_v3"
        effective_compiler_llm = self.compiler_llm
        if effective_compiler_llm is None and self.config.use_llm_policy_compiler:
            effective_compiler_llm = self.guard_llm
        if self._precompiled_policy is not None:
            graph = self._precompiled_policy
        elif self.config.enable_policy_compiler:
            graph = await self.policy_compiler.compile(
                policy_text,
                available_tools,
                llm_client=effective_compiler_llm,
                model_revision=self.config.compiler_model_revision,
                disable_thinking=self.config.disable_thinking,
                fail_loudly=self.config.fail_loudly_on_compiler_error,
                strict_entity_v3=strict_v3,
            )
        else:
            graph = CompiledPolicyGraph(
                policy_hash="compiler_disabled",
                source="disabled",
                has_confirmation_clause=False,
                tool_rules={},
                compiler_mode="disabled",
            )

        base = AuthorityLedger(policy_graph=graph, config=self.config)
        base.recompute_mode()
        return base

    def _sync_discovered_tools(self, ledger: AuthorityLedger, obs: GuardObservation) -> None:
        """Merge newly discovered mid-episode tools into policy_graph without clobbering rules."""
        if not self.config.enable_policy_compiler or not obs.available_tools:
            return
        missing = []
        for raw in obs.available_tools:
            fn = raw.get("function", raw) if isinstance(raw, Mapping) else {}
            tname = str(fn.get("name", "")).strip()
            if tname and tname not in ledger.policy_graph.tool_rules:
                missing.append(raw)
        if not missing:
            return
        policy_text = obs.policy_text or self._episode_policy_text
        strict_v3 = self.config.policy_enforcement_mode == "strict_entity_v3"
        extra_graph = compile_policy_deterministic(
            policy_text, obs.available_tools, strict_entity_v3=strict_v3
        )
        for tname, rule in extra_graph.tool_rules.items():
            if tname not in ledger.policy_graph.tool_rules:
                ledger.policy_graph.tool_rules[tname] = rule
            elif strict_v3 and rule.prerequisites:
                # P0-1: dynamically discovered read tools monotonically add missing prerequisites
                existing = ledger.policy_graph.tool_rules[tname]
                seen_pr = {(p.any_of_tools, p.required_fact_key) for p in existing.prerequisites}
                for pr in rule.prerequisites:
                    sig_pr = (pr.any_of_tools, pr.required_fact_key)
                    if sig_pr not in seen_pr:
                        existing.prerequisites.append(pr)
                        seen_pr.add(sig_pr)

    async def _ensure_ledger(self, obs: GuardObservation) -> AuthorityLedger:
        if self._ledger is None:
            self._ledger = await self._build_base_ledger(obs)
        self._sync_discovered_tools(self._ledger, obs)
        return self._ledger

    async def on_turn_start(self, obs: GuardObservation) -> TurnStartResult:
        """Compute staged ledger update WITHOUT mutating `self._ledger` (even on Turn 0!)."""
        base_ledger = await self._build_base_ledger(obs)
        staged_ledger, usage, telemetry = await self.tracker.compute_staged_update(obs, base_ledger)
        commit_token = f"turn:{obs.turn_index}:{uuid.uuid4().hex}"
        return TurnStartResult(
            usage=usage,
            staged_state=(commit_token, staged_ledger, telemetry),
            skipped=bool(telemetry.get("llm_skipped", False)),
            metadata=telemetry,
        )

    def commit_turn_start(self, obs: GuardObservation, result: Any) -> None:
        """Idempotently and atomically swap staged ledger into live state (zero awaits)."""
        if (
            isinstance(result, TurnStartResult)
            and isinstance(result.staged_state, tuple)
            and len(result.staged_state) == 3
        ):
            commit_token, staged_ledger, telemetry = result.staged_state
            if commit_token in self._committed_turn_tokens:
                return  # Idempotent: duplicate commit call NEVER double-counts telemetry!
            self._committed_turn_tokens.add(commit_token)
            self._ledger = staged_ledger
            self.tracker.record_committed_telemetry(telemetry)
            obs.guard_scratchpad.update(telemetry)
            obs.guard_scratchpad["policy_hash"] = staged_ledger.policy_graph.policy_hash
            obs.guard_scratchpad["epoch"] = staged_ledger.active_authority.epoch

    def on_turn_abort(self, obs: GuardObservation) -> None:
        """Uncommitted staged updates are discarded automatically when Main raises an exception."""
        _ = obs
        return None

    async def on_tool_call_commit(self, obs: GuardObservation, call: ToolCall) -> GuardVerdict:
        """Execute sub-ms symbolic commit verifier V(c_t, S_t)."""
        from async_authority_guard.commit_gate import verify_commit_gate_caller_integrity
        from async_authority_guard.config import _PRIMARY_CONFIRMATORY_NAMES

        if self.config.confirmatory_mode or self.name in _PRIMARY_CONFIRMATORY_NAMES:
            verify_commit_gate_caller_integrity(self.commit_gate)
        ledger = await self._ensure_ledger(obs)
        return await self.commit_gate.verify(obs, call, ledger)

    async def on_tool_result(
        self,
        obs: GuardObservation,
        call: ToolCall,
        result: Any,
        *,
        is_error: bool = False,
    ) -> None:
        """Consume single-use witness and record non-error tool observation idempotently."""
        ledger = await self._ensure_ledger(obs)
        result_text = result if isinstance(result, str) else str(result)
        effective_error, _ = is_structured_tool_error(result, is_error=bool(is_error))

        self.commit_gate.consume_witness(call, ledger, succeeded=not effective_error)
        if effective_error:
            # Blocker #11b: explicitly poison call_id + payload so errored call NEVER enters F_t!
            ledger.facts.mark_non_fact_call(
                tool_name=call.name,
                call_id=call.call_id or None,
                payload_text=result_text,
            )
            return

        cid = call.call_id or None
        strict_v3 = self.config.policy_enforcement_mode == "strict_entity_v3"
        rule_mut = bool(ledger.policy_graph.get_rule(call.name).mutating) if call.name else False
        ingested = ledger.facts.ingest_tool_output(
            call.name,
            result,
            call_arguments=call.arguments,
            call_id=cid,
            is_error=False,
            from_message_history=False,
            mutating=rule_mut,
            strict_entity_v3=strict_v3,
        )
        if ingested:
            from async_authority_guard.config import _PRIMARY_CONFIRMATORY_NAMES
            from async_authority_guard.ledger import score_and_record_tool_output_taint

            req_neural = bool(
                self.config.confirmatory_mode or self.name in _PRIMARY_CONFIRMATORY_NAMES
            )
            await score_and_record_tool_output_taint(
                ledger.taint,
                self.taint_encoder,
                tool_name=call.name,
                text=result_text,
                threshold=self.config.taint_threshold,
                enable_taint_encoder=self.config.enable_taint_encoder,
                clause_taint_mode=self.config.clause_taint_mode,
                require_neural=req_neural,
                update_clause_index=True,
            )
