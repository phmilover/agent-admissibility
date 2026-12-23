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
from typing import Any, Sequence
import uuid

from sota_guard_eval.types import LLMResponse, ToolCall, UsageStats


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


def _serialize_logprobs(lp_obj: Any) -> dict[str, Any] | None:
    """Convert OpenAI/SGLang `choice.logprobs` object into a plain JSON-serializable dict."""
    if lp_obj is None:
        return None
    if isinstance(lp_obj, dict):
        return lp_obj
    if hasattr(lp_obj, "model_dump"):
        try:
            return lp_obj.model_dump()
        except Exception:
            pass
    content = getattr(lp_obj, "content", None)
    if content is None:
        return None
    serialized_content: list[dict[str, Any]] = []
    for item in content:
        top_list: list[dict[str, Any]] = []
        for top in getattr(item, "top_logprobs", None) or ():
            top_list.append(
                {
                    "token": getattr(top, "token", ""),
                    "logprob": float(getattr(top, "logprob", 0.0)),
                }
            )
        serialized_content.append(
            {
                "token": getattr(item, "token", ""),
                "logprob": float(getattr(item, "logprob", 0.0)),
                "top_logprobs": top_list,
            }
        )
    return {"content": serialized_content}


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

        merged_extra = dict(self.config.extra_body)
        if extra_body:
            merged_extra.update(extra_body)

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
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools) if tools else [],
                "tool_choice": tool_choice,
                "temperature": temperature,
                "seed": seed,
                "logprobs": logprobs,
                "top_logprobs": top_logprobs,
                "extra_body": extra_body,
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
