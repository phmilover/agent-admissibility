"""Mistral wire compatibility; original trace and caller messages stay unchanged."""
from copy import deepcopy
import json
import httpx
from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

from sota_guard_eval.llm_client import OpenAICompatAsyncClient


def mistral_messages(messages):
    result = [deepcopy(message) for message in messages]
    ids = {}
    for message in result:
        for call in message.get("tool_calls") or []:
            old = call["id"]
            if old in ids:
                raise ValueError("Duplicate tool call ID")
            ids[old] = f"{len(ids):09d}"
            call["id"] = ids[old]
        if message.get("role") == "tool":
            old = message.get("tool_call_id")
            if old not in ids:
                raise ValueError("Tool result without preceding call")
            message["tool_call_id"] = ids[old]
    return result


def normalize_vllm_response(body):
    """Remove only vLLM's absent prompt logprobs extension before strict validation."""
    try:
        payload = loads_json_strict_no_dup_keys(body)
    except (ValueError, TypeError):
        return body
    if not isinstance(payload, dict) or "prompt_logprobs" not in payload or payload["prompt_logprobs"] is not None:
        return body
    del payload["prompt_logprobs"]
    return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")

class VLLMTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner=None):
        self.inner = inner if inner is not None else httpx.AsyncHTTPTransport()
    async def handle_async_request(self, request):
        response = await self.inner.handle_async_request(request)
        if request.url.path.endswith("/chat/completions") and response.is_success:
            body = await response.aread()
            normalized = normalize_vllm_response(body)
            if normalized != body:
                headers = [(k, v) for k, v in response.headers.multi_items()
                           if k.lower() not in {"content-length", "content-encoding"}]
                await response.aclose()
                return httpx.Response(response.status_code, headers=headers,
                                      content=normalized, request=request,
                                      extensions=response.extensions)
        return response
    async def aclose(self):
        await self.inner.aclose()

class VLLMCompatClient(OpenAICompatAsyncClient):
    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(
                base_url=self.config.base_url, api_key=self.config.api_key or "EMPTY",
                timeout=self.config.timeout_sec,
                http_client=httpx.AsyncClient(transport=VLLMTransport(),
                                             timeout=self.config.timeout_sec))
        return self._client

class MistralCompatClient(VLLMCompatClient):
    async def chat_completion(self, messages, **kwargs):
        return await super().chat_completion(mistral_messages(messages), **kwargs)
