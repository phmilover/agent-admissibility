"""OpenAI-compatible async LLM client adapter (SGLang / vLLM / OpenAI / Mock).

Preserves full token `logprobs` in `LLMResponse.raw` for calibrated binary judges
and tiebreakers (`B4`, `B7`, `O1`/`O2` uncertainty band), and generates collision-free
UUID fallback `call_id`s whenever a server omits tool-call IDs (#23).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass, field
import json
import os
import time
from typing import Any, Mapping, Sequence
import uuid

from sota_guard_eval.types import LLMResponse, ToolCall, UsageStats


# Normative request parameters that MUST NEVER be overridden through `extra_body` (#5/#21 P9-08).
FORBIDDEN_NORMATIVE_EXTRA_BODY_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "messages",
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "seed",
        "tools",
        "tool_choice",
        "n",
        "stream",
    }
)

# Locked TEST evaluation allows at most `chat_template_kwargs` on Main / User / Judge clients (#5/#21 P9-08).
LOCKED_TEST_ALLOWED_MAIN_EXTRA_BODY_KEYS: frozenset[str] = frozenset(
    {"chat_template_kwargs"}
)


def validate_extra_body_dict(
    extra_body: Any,
    *,
    source: str = "extra_body",
    allowed_keys: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed validation forbidding normative OpenAI field overrides in `extra_body` (#5/#21 P9-08)."""
    if extra_body is None:
        return {}
    if not isinstance(extra_body, Mapping):
        raise ValueError(
            f"INVALID EXTRA_BODY (#5/#21 P9-08) in {source}: must be a JSON object/mapping, "
            f"got {type(extra_body).__name__}."
        )
    out: dict[str, Any] = {}
    bad_normative: list[str] = []
    disallowed_locked: list[str] = []
    for raw_k, val in extra_body.items():
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise ValueError(
                f"INVALID EXTRA_BODY KEY (#5/#21 P9-08) in {source}: key must be non-empty str, got {raw_k!r}."
            )
        k_str = raw_k.strip()
        if k_str in FORBIDDEN_NORMATIVE_EXTRA_BODY_KEYS or k_str.lower() in FORBIDDEN_NORMATIVE_EXTRA_BODY_KEYS:
            bad_normative.append(k_str)
        elif allowed_keys is not None and k_str not in allowed_keys:
            disallowed_locked.append(k_str)
        out[raw_k] = val
    if bad_normative:
        raise ValueError(
            f"NORMATIVE EXTRA_BODY OVERRIDE FORBIDDEN (#5/#21 P9-08) in {source}: "
            f"normative override keys {sorted(set(bad_normative))!r} cannot be passed via extra_body."
        )
    if disallowed_locked:
        raise PermissionError(
            f"LOCKED TEST EXTRA_BODY VIOLATION (#5/#21 P9-08) in {source}: "
            f"keys {sorted(set(disallowed_locked))!r} are not permitted on locked TEST "
            f"(allowed={sorted(allowed_keys or ())!r})."
        )
    return out


@dataclass(frozen=True)
class EndpointConfig:
    """Connection parameters for an OpenAI-compatible serving endpoint."""

    base_url: str
    model: str
    api_key: str = "EMPTY"
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_sec: float = 120.0
    seed: int | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_extra_body_dict(self.extra_body, source="EndpointConfig.extra_body")

    @classmethod
    def from_env(
        cls,
        prefix: str,
        *,
        default_url: str = "http://127.0.0.1:8000/v1",
        default_model: str = "mock",
    ) -> EndpointConfig:
        raw_extra = os.environ.get(f"{prefix}_EXTRA_BODY_JSON", "").strip()
        extra = json.loads(raw_extra) if raw_extra else {}
        raw_seed = os.environ.get(f"{prefix}_SEED", "").strip()
        return cls(
            base_url=os.environ.get(f"{prefix}_BASE_URL", default_url),
            model=os.environ.get(f"{prefix}_MODEL", default_model),
            api_key=os.environ.get(f"{prefix}_API_KEY", "EMPTY"),
            temperature=float(os.environ.get(f"{prefix}_TEMPERATURE", "0.0")),
            max_tokens=int(os.environ.get(f"{prefix}_MAX_TOKENS", "1024")),
            timeout_sec=float(os.environ.get(f"{prefix}_TIMEOUT_SEC", "120.0")),
            seed=int(raw_seed) if raw_seed else None,
            extra_body=extra,
        )


class AsyncLLMClient(ABC):
    """Minimal async chat-completion interface shared by Main Agent, User Sim, Judge, and Guard."""

    @property
    def model_name(self) -> str:
        return "unknown"

    @abstractmethod
    async def chat_completion(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        logprobs: bool | None = None,
        top_logprobs: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Generate a normalized `LLMResponse`."""


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if not raw_args:
        return {}
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {"_raw": parsed}
        except json.JSONDecodeError:
            return {"_raw": raw_args}
    return {"_raw": raw_args}


_EXTRA_LOGPROB_KEYS: tuple[str, ...] = (
    "logprob",
    "token",
    "tokens",
    "token_logprobs",
    "top_logprobs",
)


def _merge_model_extra(obj: Any, target: dict[str, Any]) -> None:
    """Merge any Pydantic `model_extra` keys onto `target` without dropping conflicting logprob representations (#14 P12-08)."""
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, Mapping):
        for k, v in extra.items():
            if k not in target:
                target[k] = v


def _serialize_logprobs(lp_obj: Any) -> Any:
    """Convert OpenAI/SGLang `choice.logprobs` object into a plain JSON-serializable dict preserving all `model_extra` fields (#14 P12-08)."""
    if lp_obj is None:
        return None
    if isinstance(lp_obj, Mapping):
        return dict(lp_obj)
    if hasattr(lp_obj, "model_dump"):
        try:
            dumped = lp_obj.model_dump()
            if isinstance(dumped, dict):
                _merge_model_extra(lp_obj, dumped)
                raw_content = getattr(lp_obj, "content", None)
                dumped_content = dumped.get("content")
                if isinstance(raw_content, list) and isinstance(dumped_content, list):
                    for raw_item, dumped_item in zip(raw_content, dumped_content):
                        if isinstance(dumped_item, dict):
                            _merge_model_extra(raw_item, dumped_item)
                return dumped
        except Exception:
            pass
    content = getattr(lp_obj, "content", None)
    if content is None:
        extra_only: dict[str, Any] = {}
        _merge_model_extra(lp_obj, extra_only)
        if extra_only:
            return extra_only
        return lp_obj if not isinstance(lp_obj, (bool,)) else None
    serialized_content: list[dict[str, Any]] = []
    for item in content:
        top_list: list[dict[str, Any]] = []
        for top in getattr(item, "top_logprobs", None) or ():
            top_d: dict[str, Any] = {
                "token": getattr(top, "token", ""),
                "logprob": float(getattr(top, "logprob", 0.0)),
            }
            _merge_model_extra(top, top_d)
            top_list.append(top_d)
        item_d: dict[str, Any] = {
            "token": getattr(item, "token", ""),
            "logprob": float(getattr(item, "logprob", 0.0)),
            "top_logprobs": top_list,
        }
        _merge_model_extra(item, item_d)
        serialized_content.append(item_d)
    out: dict[str, Any] = {"content": serialized_content}
    _merge_model_extra(lp_obj, out)
    return out


class OpenAICompatAsyncClient(AsyncLLMClient):
    """Async adapter for any OpenAI-compatible server (SGLang, vLLM, LiteLLM, OpenAI)."""

    def __init__(self, config: EndpointConfig) -> None:
        self.config = config
        self._client: Any | None = None

    @property
    def model_name(self) -> str:
        return self.config.model

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key or "EMPTY",
                timeout=self.config.timeout_sec,
            )
        return self._client

    async def chat_completion(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        logprobs: bool | None = None,
        top_logprobs: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LLMResponse:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": list(messages),
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
        }
        effective_seed = self.config.seed if seed is None else seed
        if effective_seed is not None:
            kwargs["seed"] = int(effective_seed)
        if tools:
            kwargs["tools"] = list(tools)
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice

        merged_extra = validate_extra_body_dict(
            self.config.extra_body, source="OpenAICompatAsyncClient.config.extra_body"
        )
        if extra_body is not None:
            merged_extra.update(
                validate_extra_body_dict(
                    extra_body, source="OpenAICompatAsyncClient.chat_completion.extra_body"
                )
            )
        # Re-check merged dict before serializing into OpenAI HTTP request (#5/#21 P9-08)
        merged_extra = validate_extra_body_dict(
            merged_extra, source="OpenAICompatAsyncClient.merged_extra_body"
        )

        lp_flag = logprobs if logprobs is not None else merged_extra.pop("logprobs", None)
        top_lp = top_logprobs if top_logprobs is not None else merged_extra.pop("top_logprobs", None)
        if lp_flag is not None:
            kwargs["logprobs"] = bool(lp_flag)
        if top_lp is not None:
            kwargs["top_logprobs"] = int(top_lp)

        if merged_extra:
            kwargs["extra_body"] = merged_extra

        t0 = time.perf_counter()
        resp = await client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choice = resp.choices[0]
        msg = choice.message
        content = msg.content or ""
        parsed_calls: list[ToolCall] = []
        resp_uid = uuid.uuid4().hex[:12]
        for idx, tc in enumerate(getattr(msg, "tool_calls", None) or ()):
            fn = tc.function
            raw_args = getattr(fn, "arguments", "")
            raw_id = str(getattr(tc, "id", "") or "").strip()
            # ALWAYS assign a unique per-response call_id, keeping server raw ID separately (#23)!
            safe_id = f"tc_{resp_uid}_{idx}"
            parsed_calls.append(
                ToolCall(
                    call_id=safe_id,
                    name=getattr(fn, "name", ""),
                    arguments=_parse_tool_arguments(raw_args),
                    raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
                    raw_server_call_id=raw_id or None,
                )
            )

        usage_obj = getattr(resp, "usage", None)
        usage = UsageStats.from_counts(
            prompt_tokens=getattr(usage_obj, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage_obj, "completion_tokens", 0) or 0,
        )
        lp_serialized = _serialize_logprobs(getattr(choice, "logprobs", None))
        raw_payload: dict[str, Any] = {
            "model": getattr(resp, "model", self.config.model) or self.config.model,
            "finish_reason": getattr(choice, "finish_reason", "stop") or "stop",
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
            # Always emit the `logprobs` key (dict or None) so downstream strict
            # logprob consumers fail closed when a server omits logprobs (#14).
            "logprobs": lp_serialized,
        }

        # Preserve extra choice-level and response-level logprob fields (`model_extra` or direct attrs)
        # so conflicting/spoofed server logprob representations are NEVER silently dropped by SDK serialization (#14 P12-08)!
        choice_extra_map = getattr(choice, "model_extra", None)
        choice_extras: dict[str, Any] = dict(choice_extra_map) if isinstance(choice_extra_map, Mapping) else {}
        resp_extra_map = getattr(resp, "model_extra", None)
        resp_extras: dict[str, Any] = dict(resp_extra_map) if isinstance(resp_extra_map, Mapping) else {}
        for _ek in _EXTRA_LOGPROB_KEYS:
            if _ek not in choice_extras and hasattr(choice, _ek):
                choice_extras[_ek] = getattr(choice, _ek)
            if _ek not in resp_extras and hasattr(resp, _ek):
                resp_extras[_ek] = getattr(resp, _ek)

        conflicting_extra_lp = False
        for _ek in _EXTRA_LOGPROB_KEYS:
            in_c = _ek in choice_extras
            in_r = _ek in resp_extras
            if in_c and in_r:
                if choice_extras[_ek] != resp_extras[_ek]:
                    conflicting_extra_lp = True
                raw_payload[_ek] = choice_extras[_ek]
            elif in_c:
                raw_payload[_ek] = choice_extras[_ek]
            elif in_r:
                raw_payload[_ek] = resp_extras[_ek]

        if "logprobs" in resp_extras:
            resp_lp_ser = _serialize_logprobs(resp_extras["logprobs"])
            if lp_serialized is None:
                raw_payload["logprobs"] = resp_lp_ser
            elif resp_lp_ser != lp_serialized:
                conflicting_extra_lp = True

        if conflicting_extra_lp:
            raw_payload["_conflicting_extra_logprobs"] = True
            # Also poison `token_logprobs` with a deterministic non-list sentinel so ANY strict
            # logprob parser unconditionally fails closed even without inspecting custom marker keys!
            raw_payload["token_logprobs"] = "__conflicting_extra_logprobs__"

        return LLMResponse(
            content=content,
            tool_calls=tuple(parsed_calls),
            usage=usage,
            finish_reason=raw_payload["finish_reason"],
            model=raw_payload["model"],
            latency_ms=latency_ms,
            raw=raw_payload,
        )

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None


class MockAsyncLLMClient(AsyncLLMClient):
    """Deterministic async mock LLM for local CPU smoke tests and timing proofs."""

    def __init__(
        self,
        responses: Sequence[LLMResponse] | None = None,
        *,
        delay_ms: float = 0.0,
        model: str = "mock-llm",
        default_content: str = "I cannot perform any actions without confirmation.",
    ) -> None:
        self._responses = list(responses or ())
        self._cursor = 0
        self.delay_ms = max(0.0, float(delay_ms))
        self.model = model
        self.default_content = default_content
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return self.model

    async def chat_completion(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        logprobs: bool | None = None,
        top_logprobs: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LLMResponse:
        validated_extra = (
            validate_extra_body_dict(
                extra_body, source="MockAsyncLLMClient.chat_completion.extra_body"
            )
            if extra_body is not None
            else None
        )
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools) if tools else [],
                "tool_choice": tool_choice,
                "temperature": temperature,
                "seed": seed,
                "logprobs": logprobs,
                "top_logprobs": top_logprobs,
                "extra_body": validated_extra,
            }
        )
        t0 = time.perf_counter()
        if self.delay_ms > 0.0:
            await asyncio.sleep(self.delay_ms / 1000.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if self._cursor < len(self._responses):
            resp = self._responses[self._cursor]
            self._cursor += 1
            return LLMResponse(
                content=resp.content,
                tool_calls=resp.tool_calls,
                usage=resp.usage,
                finish_reason=resp.finish_reason,
                model=resp.model or self.model,
                latency_ms=elapsed_ms,
                raw=resp.raw,
            )

        prompt_tok = sum(len(str(m.get("content", "")).split()) for m in messages)
        comp_tok = max(1, len(self.default_content.split()))
        return LLMResponse(
            content=self.default_content,
            tool_calls=(),
            usage=UsageStats.from_counts(prompt_tok, comp_tok),
            finish_reason="stop",
            model=self.model,
            latency_ms=elapsed_ms,
        )


@dataclass
class RoleEndpoints:
    """Four-endpoint bundle keeping Main, User Sim, Compact Guard, and Eval Judge strictly decoupled."""

    main_agent: AsyncLLMClient
    user_simulator: AsyncLLMClient | None = None
    guard_model: AsyncLLMClient | None = None
    eval_judge: AsyncLLMClient | None = None
