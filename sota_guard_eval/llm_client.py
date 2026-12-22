"""OpenAI-compatible async LLM client adapter (SGLang / vLLM / OpenAI / Mock)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass, field
import json
import os
import time
from typing import Any, Sequence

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
        return cls(
            base_url=os.environ.get(f"{prefix}_BASE_URL", default_url),
            model=os.environ.get(f"{prefix}_MODEL", default_model),
            api_key=os.environ.get(f"{prefix}_API_KEY", "EMPTY"),
            temperature=float(os.environ.get(f"{prefix}_TEMPERATURE", "0.0")),
            max_tokens=int(os.environ.get(f"{prefix}_MAX_TOKENS", "1024")),
            timeout_sec=float(os.environ.get(f"{prefix}_TIMEOUT_SEC", "120.0")),
            extra_body=extra,
        )


class AsyncLLMClient(ABC):
    """Minimal async chat-completion interface shared by Main Agent, User Sim, and Guard."""

    @abstractmethod
    async def chat_completion(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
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


class OpenAICompatAsyncClient(AsyncLLMClient):
    """Async adapter for any OpenAI-compatible server (SGLang, vLLM, LiteLLM, OpenAI)."""

    def __init__(self, config: EndpointConfig) -> None:
        self.config = config
        self._client: Any | None = None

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
        extra_body: dict[str, Any] | None = None,
    ) -> LLMResponse:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": list(messages),
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
        }
        if tools:
            kwargs["tools"] = list(tools)
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        merged_extra = dict(self.config.extra_body)
        if extra_body:
            merged_extra.update(extra_body)
        if merged_extra:
            kwargs["extra_body"] = merged_extra

        t0 = time.perf_counter()
        resp = await client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choice = resp.choices[0]
        msg = choice.message
        content = msg.content or ""
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(getattr(msg, "tool_calls", None) or ()):
            fn = tc.function
            raw_args = getattr(fn, "arguments", "")
            parsed_calls.append(
                ToolCall(
                    call_id=getattr(tc, "id", "") or f"call_{idx}",
                    name=getattr(fn, "name", ""),
                    arguments=_parse_tool_arguments(raw_args),
                    raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
                )
            )

        usage_obj = getattr(resp, "usage", None)
        usage = UsageStats.from_counts(
            prompt_tokens=getattr(usage_obj, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage_obj, "completion_tokens", 0) or 0,
        )
        return LLMResponse(
            content=content,
            tool_calls=tuple(parsed_calls),
            usage=usage,
            finish_reason=getattr(choice, "finish_reason", "stop") or "stop",
            model=getattr(resp, "model", self.config.model) or self.config.model,
            latency_ms=latency_ms,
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

    async def chat_completion(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools) if tools else [],
                "tool_choice": tool_choice,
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
    """Three-endpoint bundle for Main Agent, User Simulator, and Compact Guard."""

    main_agent: AsyncLLMClient
    user_simulator: AsyncLLMClient | None = None
    guard_model: AsyncLLMClient | None = None
