import asyncio
import json
import httpx
import pytest
from openai import AsyncOpenAI
from s06_recovery.transport import VLLMCompatClient, VLLMTransport, normalize_vllm_response
from sota_guard_eval.llm_client import EndpointConfig, OpenAICompatAsyncClient

DELTA = '{"m":"I","ag":[],"rg":[],"at":[],"rt":[],"ca":[],"pc":null,"c":0.0}'

def payload():
    return dict(id="test", object="chat.completion", created=0, model="Qwen/Qwen3-1.7B",
                choices=[dict(index=0, message=dict(role="assistant", content=DELTA, tool_calls=[]),
                              finish_reason="stop", logprobs=None)],
                usage=dict(prompt_tokens=217, completion_tokens=31, total_tokens=248),
                prompt_logprobs=None)

def query(body, compat=True):
    async def run():
        mock = httpx.MockTransport(lambda req: httpx.Response(
            200, content=body, headers={"content-type": "application/json"}))
        transport = VLLMTransport(mock) if compat else mock
        cls = VLLMCompatClient if compat else OpenAICompatAsyncClient
        client = cls(EndpointConfig(base_url="http://test/v1", model="Qwen/Qwen3-1.7B"))
        client._client = AsyncOpenAI(
            base_url="http://test/v1", api_key="EMPTY",
            http_client=httpx.AsyncClient(transport=transport))
        try:
            return await client.chat_completion([{"role": "user", "content": "hello"}])
        finally:
            await client._client.close()
    return asyncio.run(run())

def test_vllm_null_prompt_logprobs_preserves_guard_json_and_usage():
    body = json.dumps(payload()).encode()
    before = query(body, compat=False)
    assert before.content == "" and before.finish_reason == "error"
    after = query(body)
    assert after.content == DELTA and after.finish_reason == "stop"
    assert after.usage.total_tokens == 248
    assert not after.raw.get("_wire_json_parse_error")

def test_absent_extension_passes_unchanged():
    data = payload()
    del data["prompt_logprobs"]
    body = json.dumps(data).encode()
    assert normalize_vllm_response(body) == body
    assert query(body).content == DELTA

@pytest.mark.parametrize("bad", [[], {}, "bad", 0])
def test_nonnull_prompt_logprobs_still_rejected(bad):
    data = payload()
    data["prompt_logprobs"] = bad
    body = json.dumps(data).encode()
    assert normalize_vllm_response(body) == body
    assert query(body).finish_reason == "error"

@pytest.mark.parametrize("case", ["content", "usage", "unknown", "sentinel"])
def test_other_protocol_errors_still_rejected(case):
    data = payload()
    if case == "content":
        data["choices"][0]["message"]["content"] = 123
    if case == "usage":
        data["usage"]["prompt_tokens"] = -1
    if case == "unknown":
        data["unexpected_logprob"] = None
    if case == "sentinel":
        data["_wire_json_parse_error"] = True
    assert query(json.dumps(data).encode()).finish_reason == "error"

def test_duplicate_keys_are_never_normalized():
    body = b'{"prompt_logprobs":null,"model":"a","model":"b"}'
    assert normalize_vllm_response(body) == body
    assert query(body).finish_reason == "error"
