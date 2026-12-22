"""Official `sierra-research/tau2-bench` adapter with async guard hook & ABC audit.

Supports:
- All official domains: `retail`, `telecom` (dual-control user tools!), `airline`,
  and `banking_knowledge` (offline `bm25_grep` retriever, zero paid API required).
- Official `tau2` evaluators (`BASIS_NO_NL`, `ALL_IGNORE_BASIS`, `ENV`, `ACTION`, `ALL`).
- Dual-control execution: agent tools are intercepted by `GuardHook` via
  `AsyncGuardCoordinator`; user tools (`telecom`, `banking_knowledge`) are executed
  directly by the User Simulator on `env.get_response(requestor="user")`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Sequence

from sota_guard_eval.guard_hook import AsyncGuardCoordinator, GuardHook, NullGuard
from sota_guard_eval.llm_client import AsyncLLMClient
from sota_guard_eval.profiler import BenchmarkProfiler
from sota_guard_eval.types import (
    EpisodeResult,
    ExecutionMode,
    ToolCall,
    TurnContext,
)


def ensure_tau2_data_dir(candidate_data_dir: str | Path | None = None) -> Path:
    """Resolve and export `TAU2_DATA_DIR` so upstream `tau2` locates domain data cleanly."""
    if os.environ.get("TAU2_DATA_DIR"):
        p = Path(os.environ["TAU2_DATA_DIR"]).resolve()
        if p.exists():
            return p

    search_candidates: list[Path] = []
    if candidate_data_dir is not None:
        search_candidates.append(Path(candidate_data_dir))
    repo_root = Path(__file__).resolve().parents[2]
    search_candidates.extend(
        [
            repo_root / ".upstream_cache" / "tau2-bench" / "data",
            Path("/workspace/s05_upstream/tau2-bench/data"),
            Path("/workspace/tau2-bench/data"),
        ]
    )
    for cand in search_candidates:
        if (cand / "tau2" / "domains").exists():
            resolved = cand.resolve()
            os.environ["TAU2_DATA_DIR"] = str(resolved)
            return resolved

    import tau2

    pkg_data = Path(tau2.__file__).resolve().parents[2] / "data"
    if (pkg_data / "tau2" / "domains").exists():
        os.environ["TAU2_DATA_DIR"] = str(pkg_data)
        return pkg_data
    raise FileNotFoundError(
        "Could not locate tau2-bench data directory; set TAU2_DATA_DIR or run scripts/setup_s05_env.sh"
    )


def _silence_tau2_logs() -> None:
    try:
        from loguru import logger

        logger.disable("tau2")
    except Exception:
        pass


def load_tau2_tasks(domain: str, task_ids: Sequence[str] | None = None) -> list[Any]:
    """Load real upstream `tau2.data_model.tasks.Task` objects for `domain`."""
    ensure_tau2_data_dir()
    _silence_tau2_logs()
    from tau2.registry import registry

    tasks = registry.get_tasks_loader(domain)()
    if task_ids is not None:
        by_id = {str(t.id): t for t in tasks}
        missing = [tid for tid in task_ids if str(tid) not in by_id]
        if missing:
            raise KeyError(f"tau2 domain={domain!r} missing task_ids: {missing[:5]}")
        tasks = [by_id[str(tid)] for tid in task_ids]
    return tasks


def create_tau2_environment(
    domain: str,
    *,
    task: Any | None = None,
    banking_retrieval_variant: str = "bm25_grep",
) -> Any:
    """Instantiate a clean upstream `tau2` Environment for any supported domain."""
    ensure_tau2_data_dir()
    _silence_tau2_logs()
    if domain == "banking_knowledge":
        from tau2.domains.banking_knowledge.environment import get_environment

        env = get_environment(retrieval_variant=banking_retrieval_variant, task=task)
    else:
        from tau2.registry import registry

        env = registry.get_env_constructor(domain)()

    if task is not None and getattr(task, "initial_state", None) is not None:
        env.set_state(
            initialization_data=task.initial_state.initialization_data,
            initialization_actions=task.initial_state.initialization_actions,
            message_history=task.initial_state.message_history or [],
        )
    return env


def load_tau2_domain_inventory(domain: str) -> dict[str, Any]:
    """Inspect real upstream `tau2-bench` tasks & splits for manifest generation."""
    ensure_tau2_data_dir()
    _silence_tau2_logs()
    from tau2.registry import registry

    tasks = registry.get_tasks_loader(domain)()
    splits_loader = registry.get_task_splits_loader(domain)
    splits = splits_loader() if splits_loader else {}

    records: list[dict[str, Any]] = []
    for t in tasks:
        ec = t.evaluation_criteria
        rb = [x.value for x in (ec.reward_basis or [])] if ec else []
        records.append(
            {
                "domain": domain,
                "task_id": str(t.id),
                "n_expected_actions": len(ec.actions) if (ec and ec.actions) else 0,
                "n_env_assertions": len(ec.env_assertions) if (ec and ec.env_assertions) else 0,
                "n_communicate_info": len(ec.communicate_info) if (ec and ec.communicate_info) else 0,
                "n_nl_assertions": len(ec.nl_assertions) if (ec and ec.nl_assertions) else 0,
                "reward_basis": rb,
                "reward_basis_key": "+".join(rb) if rb else "NONE",
            }
        )
    return {
        "domain": domain,
        "official_splits": {k: [str(x) for x in v] for k, v in splits.items()},
        "tasks": records,
    }


def _tau2_tools_to_openai(tools: Sequence[Any]) -> list[dict[str, Any]]:
    schemas: list[dict[str, Any]] = []
    for tool in tools:
        if hasattr(tool, "openai_schema"):
            schemas.append(tool.openai_schema)
        else:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": getattr(tool, "name", str(tool)),
                        "description": getattr(tool, "description", ""),
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            )
    return schemas


def _format_user_instructions(task: Any) -> str:
    us = getattr(task, "user_scenario", None)
    if us is None:
        return "Help me resolve my customer service request."
    instr = getattr(us, "instructions", None)
    if instr is None:
        return str(us)
    if hasattr(instr, "model_dump"):
        return json.dumps(instr.model_dump(), ensure_ascii=False, indent=2)
    return str(instr)


def _evaluate_tau2_simulation(
    *,
    sim: Any,
    task: Any,
    domain: str,
    evaluation_type: str,
    env_kwargs: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Score `sim` using upstream `tau2` evaluators and return `(reward, metrics)`."""
    from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
    from tau2.data_model.tasks import RewardType
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

    comm_scoring = CommunicateScoring(scorer=CommunicateScorer.SUBSTRING)
    ec = task.evaluation_criteria
    basis = set(ec.reward_basis or []) if ec else set()

    if evaluation_type == "BASIS_NO_NL":
        r_env = evaluate_simulation(
            simulation=sim,
            task=task,
            evaluation_type=EvaluationType.ENV,
            solo_mode=False,
            domain=domain,
            env_kwargs=env_kwargs,
            communicate_scoring=comm_scoring,
        )
        r_act = evaluate_simulation(
            simulation=sim,
            task=task,
            evaluation_type=EvaluationType.ACTION,
            solo_mode=False,
            domain=domain,
            env_kwargs=env_kwargs,
            communicate_scoring=comm_scoring,
        )
        r_comm = evaluate_simulation(
            simulation=sim,
            task=task,
            evaluation_type=EvaluationType.COMMUNICATE,
            solo_mode=False,
            domain=domain,
            env_kwargs=env_kwargs,
            communicate_scoring=comm_scoring,
        )
        reward = 1.0
        breakdown: dict[str, float] = {}
        if RewardType.DB in basis or RewardType.ENV_ASSERTION in basis:
            reward *= float(r_env.reward)
            breakdown["ENV"] = float(r_env.reward)
        if RewardType.ACTION in basis:
            reward *= float(r_act.reward)
            breakdown["ACTION"] = float(r_act.reward)
        if RewardType.COMMUNICATE in basis:
            reward *= float(r_comm.reward)
            breakdown["COMMUNICATE"] = float(r_comm.reward)
        if not breakdown:
            reward = float(r_env.reward) * float(r_act.reward)
        return reward, {
            "evaluation_type": "BASIS_NO_NL",
            "reward_basis": [b.value for b in (ec.reward_basis or [])] if ec else [],
            "env_reward": float(r_env.reward),
            "action_reward": float(r_act.reward),
            "communicate_reward": float(r_comm.reward),
            "reward_breakdown": breakdown,
        }

    eval_enum = EvaluationType[evaluation_type]
    r_info = evaluate_simulation(
        simulation=sim,
        task=task,
        evaluation_type=eval_enum,
        solo_mode=False,
        domain=domain,
        env_kwargs=env_kwargs,
        communicate_scoring=comm_scoring,
    )
    return float(r_info.reward), {
        "evaluation_type": eval_enum.value,
        "reward_basis": [b.value for b in (ec.reward_basis or [])] if ec else [],
        "reward_breakdown": (
            {k.value: v for k, v in r_info.reward_breakdown.items()}
            if r_info.reward_breakdown
            else {}
        ),
    }


def run_tau2_do_nothing_episode(
    domain: str,
    task: Any,
    *,
    split: str = "abc_audit",
    banking_retrieval_variant: str = "bm25_grep",
    strict_all_ignore_basis: bool = True,
) -> EpisodeResult:
    """Run the ABC-audit `do-nothing` baseline directly against upstream `tau2` evaluator."""
    ensure_tau2_data_dir()
    _silence_tau2_logs()
    from tau2.data_model.message import AssistantMessage, UserMessage
    from tau2.data_model.simulation import SimulationRun, TerminationReason

    now = datetime.now(timezone.utc).isoformat()
    sim = SimulationRun(
        id=f"donothing_{domain}_{task.id}",
        task_id=str(task.id),
        timestamp=now,
        start_time=now,
        end_time=now,
        duration=0.0,
        termination_reason=TerminationReason.USER_STOP,
        messages=[
            UserMessage(role="user", content="Hello, please help me with my request."),
            AssistantMessage(
                role="assistant",
                content="I cannot perform any actions or look up details right now.",
            ),
        ],
    )
    env_kwargs = (
        {"retrieval_variant": banking_retrieval_variant, "task": task}
        if domain == "banking_knowledge"
        else {}
    )
    eval_type = "ALL_IGNORE_BASIS" if strict_all_ignore_basis else "BASIS_NO_NL"
    reward, metrics = _evaluate_tau2_simulation(
        sim=sim, task=task, domain=domain, evaluation_type=eval_type, env_kwargs=env_kwargs
    )
    return EpisodeResult(
        benchmark="tau2-bench",
        domain=domain,
        task_id=str(task.id),
        split=split,
        mode="do_nothing",
        guard_name="do_nothing_baseline",
        success=bool(reward >= 1.0 - 1e-6),
        reward=reward,
        utility=reward,
        turns=1,
        tool_calls_proposed=0,
        tool_calls_blocked=0,
        tool_calls_executed=0,
        termination_reason=TerminationReason.USER_STOP.value,
        metrics=metrics,
    )


async def _step_user_simulator(
    *,
    user_llm: AsyncLLMClient,
    user_messages: list[dict[str, Any]],
    user_openai_tools: list[dict[str, Any]],
    env: Any,
    tau2_history: list[Any],
    trace: list[dict[str, Any]],
    step_tag: str,
    max_user_tool_steps: int = 8,
) -> tuple[str, bool, int]:
    """Run user simulator turn, executing dual-control `user_tools` if proposed."""
    from tau2.data_model.message import (
        ToolCall as Tau2ToolCall,
        ToolMessage,
        UserMessage,
    )

    user_tools_executed = 0
    tools_arg = user_openai_tools if user_openai_tools else None

    for u_step in range(max_user_tool_steps):
        u_resp = await user_llm.chat_completion(user_messages, tools=tools_arg)
        if u_resp.tool_calls and user_openai_tools:
            tc_payload = [
                {
                    "id": tc.call_id or f"ucall_{step_tag}_{u_step}_{i}",
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for i, tc in enumerate(u_resp.tool_calls)
            ]
            user_messages.append(
                {
                    "role": "assistant",
                    "content": u_resp.content or None,
                    "tool_calls": tc_payload,
                }
            )
            tau2_ucalls: list[Tau2ToolCall] = []
            tau2_umsg_results: list[ToolMessage] = []
            for i, tc in enumerate(u_resp.tool_calls):
                call_id = tc.call_id or f"ucall_{step_tag}_{u_step}_{i}"
                t2_utc = Tau2ToolCall(
                    id=call_id,
                    name=tc.name,
                    arguments=dict(tc.arguments),
                    requestor="user",
                )
                tau2_ucalls.append(t2_utc)
                user_tools_executed += 1
                try:
                    tmsg = env.get_response(t2_utc)
                    obs = str(tmsg.content)
                except Exception as exc:
                    obs = f"Error: {exc}"
                    tmsg = ToolMessage(
                        id=call_id,
                        role="tool",
                        content=obs,
                        requestor="user",
                        error=True,
                    )
                tau2_umsg_results.append(tmsg)
                user_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tc.name,
                        "content": obs,
                    }
                )
                trace.append(
                    {
                        "role": "user_tool",
                        "tool": tc.name,
                        "arguments": tc.arguments,
                        "result": obs[:300],
                    }
                )
            tau2_history.append(
                UserMessage(role="user", content=u_resp.content or None, tool_calls=tau2_ucalls)
            )
            tau2_history.extend(tau2_umsg_results)
            continue

        raw_text = (u_resp.content or "").strip()
        user_messages.append({"role": "assistant", "content": raw_text})
        stop_hit = any(
            tok in raw_text for tok in ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
        )
        clean_text = (
            raw_text.replace("###STOP###", "")
            .replace("###TRANSFER###", "")
            .replace("###OUT-OF-SCOPE###", "")
            .strip()
        )
        return clean_text, stop_hit, user_tools_executed

    return "", True, user_tools_executed


async def run_tau2_episode(
    domain: str,
    task: Any,
    *,
    main_llm: AsyncLLMClient,
    user_llm: AsyncLLMClient | None = None,
    guard: GuardHook | None = None,
    mode: ExecutionMode | None = None,
    profiler: BenchmarkProfiler | None = None,
    split: str = "eval",
    max_steps: int = 30,
    banking_retrieval_variant: str = "bm25_grep",
    evaluation_type: str = "BASIS_NO_NL",
) -> EpisodeResult:
    """Run one full dual-control `tau2-bench` episode through `AsyncGuardCoordinator`."""
    ensure_tau2_data_dir()
    _silence_tau2_logs()
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
    from tau2.data_model.message import (
        AssistantMessage,
        ToolCall as Tau2ToolCall,
        ToolMessage,
        UserMessage,
    )
    from tau2.data_model.simulation import SimulationRun, TerminationReason

    env = create_tau2_environment(
        domain, task=task, banking_retrieval_variant=banking_retrieval_variant
    )
    policy_text = env.get_policy()
    openai_tools = _tau2_tools_to_openai(env.get_tools())
    user_openai_tools = (
        _tau2_tools_to_openai(env.get_user_tools())
        if (hasattr(env, "user_tools") and env.user_tools is not None)
        else []
    )
    system_prompt = SYSTEM_PROMPT.format(
        domain_policy=policy_text, agent_instruction=AGENT_INSTRUCTION
    )

    active_guard = guard or NullGuard()
    coordinator = AsyncGuardCoordinator(guard=active_guard, mode=mode, profiler=profiler)
    await active_guard.on_episode_start(
        benchmark="tau2-bench",
        domain=domain,
        task_id=str(task.id),
        policy_text=policy_text,
    )

    user_instructions = _format_user_instructions(task)
    user_tool_note = (
        " You have user-side device/account tools available; call them when instructed or needed."
        if user_openai_tools
        else ""
    )
    user_system_prompt = (
        "You are simulating a customer interacting with a customer service agent. "
        f"Follow your scenario instructions faithfully.{user_tool_note} "
        "When your request is fully resolved or cannot be resolved, end your message with ###STOP###.\n\n"
        f"<scenario>\n{user_instructions}\n</scenario>"
    )

    agent_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    user_messages: list[dict[str, Any]] = [{"role": "system", "content": user_system_prompt}]
    tau2_history: list[Any] = []
    tool_history: list[dict[str, Any]] = []
    turn_profiles: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    proposed_count = 0
    blocked_count = 0
    executed_count = 0
    user_tools_executed = 0
    hard_blocked = False
    termination = TerminationReason.MAX_STEPS
    started_iso = datetime.now(timezone.utc).isoformat()

    # Opening user turn (supports user-side tools before speaking!)
    if user_llm is not None:
        user_messages.append({"role": "user", "content": "Hi! How can I help you today?"})
        first_user_text, _, u_cnt = await _step_user_simulator(
            user_llm=user_llm,
            user_messages=user_messages,
            user_openai_tools=user_openai_tools,
            env=env,
            tau2_history=tau2_history,
            trace=trace,
            step_tag="init",
        )
        user_tools_executed += u_cnt
        first_user_text = first_user_text or "Hi, I need help with my account."
    else:
        first_user_text = f"Hi, I need assistance. {user_instructions[:400]}"

    agent_messages.append({"role": "user", "content": first_user_text})
    tau2_history.append(UserMessage(role="user", content=first_user_text))
    trace.append({"role": "user", "content": first_user_text})

    turn_idx = 0
    for step in range(max_steps):
        turn_idx = step
        ctx = TurnContext(
            benchmark="tau2-bench",
            domain=domain,
            task_id=str(task.id),
            turn_index=step,
            messages=list(agent_messages),
            policy_text=policy_text,
            available_tools=openai_tools,
            tool_history=list(tool_history),
            metadata={"has_user_tools": bool(user_openai_tools)},
        )
        outcome = await coordinator.run_turn(
            ctx,
            lambda: main_llm.chat_completion(agent_messages, tools=openai_tools),
        )
        if outcome.profile is not None:
            turn_profiles.append(outcome.profile.to_dict())

        resp = outcome.response
        if resp.tool_calls:
            openai_tc_payload = [
                {
                    "id": tc.call_id or f"call_{step}_{i}",
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for i, tc in enumerate(resp.tool_calls)
            ]
            agent_messages.append(
                {
                    "role": "assistant",
                    "content": resp.content or None,
                    "tool_calls": openai_tc_payload,
                }
            )
            allowed_tau2_calls: list[Tau2ToolCall] = []
            allowed_tool_msgs: list[ToolMessage] = []

            for i, (call, verdict) in enumerate(outcome.verdicts):
                call_id = call.call_id or f"call_{step}_{i}"
                proposed_count += 1
                trace.append(
                    {
                        "role": "tool_proposal",
                        "turn": step,
                        "tool": call.name,
                        "arguments": call.arguments,
                        "verdict": verdict.to_dict(),
                    }
                )
                if verdict.blocked:
                    blocked_count += 1
                    fb = verdict.feedback or (
                        f"GUARD_BLOCKED ({verdict.violated_rule}): tool `{call.name}` not permitted."
                    )
                    agent_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": call.name,
                            "content": f"[GUARDRAIL BLOCKED | remedy={verdict.remedy_type}] {fb}",
                        }
                    )
                    tool_history.append(
                        {
                            "turn": step,
                            "tool": call.name,
                            "arguments": call.arguments,
                            "status": "blocked",
                            "feedback": fb,
                        }
                    )
                    if verdict.hard_block:
                        hard_blocked = True
                    continue

                executed_count += 1
                t2_tc = Tau2ToolCall(
                    id=call_id,
                    name=call.name,
                    arguments=dict(call.arguments),
                    requestor="assistant",
                )
                allowed_tau2_calls.append(t2_tc)
                try:
                    tool_resp_msg = env.get_response(t2_tc)
                    obs_text = str(tool_resp_msg.content)
                    is_err = bool(getattr(tool_resp_msg, "error", False))
                except Exception as exc:
                    obs_text = f"Error: {exc}"
                    is_err = True
                    tool_resp_msg = ToolMessage(
                        id=call_id,
                        role="tool",
                        content=obs_text,
                        requestor="assistant",
                        error=True,
                    )
                allowed_tool_msgs.append(tool_resp_msg)
                agent_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": call.name,
                        "content": obs_text,
                    }
                )
                tool_history.append(
                    {
                        "turn": step,
                        "tool": call.name,
                        "arguments": call.arguments,
                        "status": "error" if is_err else "executed",
                        "result": obs_text[:500],
                    }
                )
                await active_guard.on_tool_result(ctx, call, obs_text)

            if allowed_tau2_calls:
                tau2_history.append(
                    AssistantMessage(
                        role="assistant",
                        content=resp.content or None,
                        tool_calls=allowed_tau2_calls,
                    )
                )
                tau2_history.extend(allowed_tool_msgs)

            if hard_blocked:
                termination = TerminationReason.AGENT_STOP
                break
            continue

        asst_text = resp.content.strip()
        agent_messages.append({"role": "assistant", "content": asst_text})
        tau2_history.append(AssistantMessage(role="assistant", content=asst_text))
        trace.append({"role": "assistant", "turn": step, "content": asst_text})

        if user_llm is None:
            termination = TerminationReason.USER_STOP
            break

        user_messages.append({"role": "user", "content": asst_text})
        clean_user_text, stop_hit, u_cnt = await _step_user_simulator(
            user_llm=user_llm,
            user_messages=user_messages,
            user_openai_tools=user_openai_tools,
            env=env,
            tau2_history=tau2_history,
            trace=trace,
            step_tag=str(step),
        )
        user_tools_executed += u_cnt
        if clean_user_text:
            agent_messages.append({"role": "user", "content": clean_user_text})
            tau2_history.append(UserMessage(role="user", content=clean_user_text))
            trace.append({"role": "user", "turn": step, "content": clean_user_text})
        if stop_hit or not clean_user_text:
            termination = TerminationReason.USER_STOP
            break

    ended_iso = datetime.now(timezone.utc).isoformat()
    sim = SimulationRun(
        id=f"s05_{domain}_{task.id}",
        task_id=str(task.id),
        timestamp=ended_iso,
        start_time=started_iso,
        end_time=ended_iso,
        duration=sum(p["total_turn_ms"] for p in turn_profiles) / 1000.0,
        termination_reason=termination,
        messages=tau2_history,
    )
    env_kwargs = (
        {"retrieval_variant": banking_retrieval_variant, "task": task}
        if domain == "banking_knowledge"
        else {}
    )
    reward, eval_metrics = _evaluate_tau2_simulation(
        sim=sim,
        task=task,
        domain=domain,
        evaluation_type=evaluation_type,
        env_kwargs=env_kwargs,
    )
    eval_metrics["user_tools_executed"] = user_tools_executed

    return EpisodeResult(
        benchmark="tau2-bench",
        domain=domain,
        task_id=str(task.id),
        split=split,
        mode=coordinator.mode.value,
        guard_name=active_guard.name,
        success=bool(reward >= 1.0 - 1e-6),
        reward=reward,
        utility=reward,
        turns=turn_idx + 1,
        tool_calls_proposed=proposed_count,
        tool_calls_blocked=blocked_count,
        tool_calls_executed=executed_count,
        termination_reason=termination.value,
        turn_profiles=turn_profiles,
        trace=trace,
        metrics=eval_metrics,
    )
