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
import math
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
        extra = loads_json_strict_no_dup_keys(raw_extra) if raw_extra else {}
        if not isinstance(extra, dict):
            raise ValueError(f"{prefix}_EXTRA_BODY_JSON must decode to a JSON object.")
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


def _reject_duplicate_json_object_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Fail-closed JSON object hook rejecting ambiguous duplicate object keys (#14 P18-05)."""
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON object key {k!r} is forbidden in strict protocol.")
        out[k] = v
    return out


def loads_json_strict_no_dup_keys(raw: str | bytes | bytearray | memoryview) -> Any:
    """Decode JSON bytes/str strictly rejecting duplicate object keys at any nesting depth (#14 P18-05)."""
    data = bytes(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else raw
    return json.loads(data, object_pairs_hook=_reject_duplicate_json_object_keys)


def _scan_quoted_json_string_resilient(text: str, start_after_quote: int) -> tuple[str | None, int]:
    """Scan a JSON quoted string, falling back to escape-aware closing-quote scan on invalid escapes (P24-02a)."""
    from json.decoder import scanstring as _json_scanstring

    try:
        return _json_scanstring(text, start_after_quote, False)
    except (ValueError, IndexError):
        n = len(text)
        j = start_after_quote
        while j < n:
            c = text[j]
            if c == "\\":
                j += 2
                continue
            if c == '"':
                return text[start_after_quote:j], j + 1
            j += 1
        return None, n


def _scan_json_text_for_duplicate_keys(
    text: str,
    _depth: int = 0,
    *,
    _in_raw_context: bool = True,
) -> str | None:
    """Brace-balanced, syntax-error-resilient JSON object-key stack scanner (P22-02a/P23-02a/P24-02a/P25-02a)."""
    if _depth > 16:
        return None

    n = len(text)
    i = 0
    stack: list[dict[str, Any]] = []
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if not stack:
            if ch == "{":
                stack.append(
                    {
                        "kind": "obj",
                        "keys": set(),
                        "expect": "key_or_end",
                        "last_key": None,
                        "in_raw": bool(_in_raw_context and _depth > 0),
                    }
                )
                i += 1
            elif ch == "[":
                stack.append({"kind": "arr", "expect": "val_or_end", "in_raw": bool(_in_raw_context)})
                i += 1
            elif ch == '"':
                val_s, next_i = _scan_quoted_json_string_resilient(text, i + 1)
                if val_s is not None and ("{" in val_s or "[" in val_s or '"' in val_s):
                    sub_dup = _scan_json_text_for_duplicate_keys(val_s, _depth + 1, _in_raw_context=True)
                    if sub_dup is not None:
                        return sub_dup
                i = max(i + 1, next_i)
            else:
                i += 1
            continue

        top = stack[-1]
        if top["kind"] == "obj":
            if ch == "}":
                stack.pop()
                i += 1
            elif ch == ",":
                # Resilient to double commas `,,` and missing values `"oops":,` — NEVER clears enclosing frame!
                top["expect"] = "key_or_end"
                top["last_key"] = None
                i += 1
            elif ch == ":":
                top["expect"] = "val"
                i += 1
            elif ch == "{":
                child_raw = bool(top.get("in_raw") or top.get("last_key") in {"_raw", "_raw_nested"})
                top["expect"] = "comma_or_end"
                if len(stack) >= 64:
                    return None
                stack.append(
                    {"kind": "obj", "keys": set(), "expect": "key_or_end", "last_key": None, "in_raw": child_raw}
                )
                i += 1
            elif ch == "[":
                child_raw = bool(top.get("in_raw") or top.get("last_key") in {"_raw", "_raw_nested"})
                top["expect"] = "comma_or_end"
                if len(stack) >= 64:
                    return None
                stack.append({"kind": "arr", "expect": "val_or_end", "in_raw": child_raw})
                i += 1
            elif ch == '"':
                s_val, next_i = _scan_quoted_json_string_resilient(text, i + 1)
                if s_val is None:
                    i = max(i + 1, next_i)
                    continue
                k_la = next_i
                while k_la < n and text[k_la] in " \t\r\n":
                    k_la += 1
                followed_by_colon = k_la < n and text[k_la] == ":"
                exp = top["expect"]
                if exp == "val":
                    if (top.get("in_raw") or top.get("last_key") in {"_raw", "_raw_nested"}) and (
                        "{" in s_val or "[" in s_val or '"' in s_val
                    ):
                        sub_dup = _scan_json_text_for_duplicate_keys(s_val, _depth + 1, _in_raw_context=True)
                        if sub_dup is not None:
                            return sub_dup
                    top["expect"] = "comma_or_end"
                elif exp == "key_or_end" or followed_by_colon:
                    if s_val in top["keys"]:
                        return s_val
                    top["keys"].add(s_val)
                    top["last_key"] = s_val
                    top["expect"] = "colon"
                else:
                    if top.get("in_raw") and ("{" in s_val or "[" in s_val or '"' in s_val):
                        sub_dup = _scan_json_text_for_duplicate_keys(s_val, _depth + 1, _in_raw_context=True)
                        if sub_dup is not None:
                            return sub_dup
                    top["expect"] = "comma_or_end"
                i = max(i + 1, next_i)
            elif ch in "-0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_":
                j = i + 1
                while j < n and text[j] in "0123456789.eE+-abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_":
                    j += 1
                if top["expect"] == "val":
                    top["expect"] = "comma_or_end"
                i = j
            else:
                # Ignore stray characters (including mismatched `]`) without destroying enclosing object frame!
                i += 1
        else:  # arr
            if ch == "]":
                stack.pop()
                i += 1
            elif ch == "}":
                # Unclosed array inside an enclosing object: pop up to and including that enclosing object
                # so sibling/outer frames remain intact!
                if any(fr["kind"] == "obj" for fr in stack):
                    while stack and stack[-1]["kind"] == "arr":
                        stack.pop()
                    if stack and stack[-1]["kind"] == "obj":
                        stack.pop()
                i += 1
            elif ch == ",":
                top["expect"] = "val_or_end"
                i += 1
            elif ch == "{":
                top["expect"] = "comma_or_end"
                if len(stack) >= 64:
                    return None
                stack.append(
                    {
                        "kind": "obj",
                        "keys": set(),
                        "expect": "key_or_end",
                        "last_key": None,
                        "in_raw": bool(top.get("in_raw")),
                    }
                )
                i += 1
            elif ch == "[":
                top["expect"] = "comma_or_end"
                if len(stack) >= 64:
                    return None
                stack.append({"kind": "arr", "expect": "val_or_end", "in_raw": bool(top.get("in_raw"))})
                i += 1
            elif ch == '"':
                val_s, next_i = _scan_quoted_json_string_resilient(text, i + 1)
                if val_s is not None and top.get("in_raw") and ("{" in val_s or "[" in val_s or '"' in val_s):
                    sub_dup = _scan_json_text_for_duplicate_keys(val_s, _depth + 1, _in_raw_context=True)
                    if sub_dup is not None:
                        return sub_dup
                top["expect"] = "comma_or_end"
                i = max(i + 1, next_i)
            elif ch in "-0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_":
                j = i + 1
                while j < n and text[j] in "0123456789.eE+-abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_":
                    j += 1
                top["expect"] = "comma_or_end"
                i = j
            else:
                i += 1
    return None


def _has_duplicate_keys_in_json_arg_str(tc_args: str, _depth: int = 0) -> bool:
    """Return True if serialized tool_calls[].function.arguments has duplicate JSON keys at any depth (P23-03a)."""
    if _depth > 16:
        return True
    try:
        parsed = loads_json_strict_no_dup_keys(tc_args)
    except ValueError as exc:
        if not isinstance(exc, json.JSONDecodeError) and "Duplicate JSON object key" in str(exc):
            return True
        if _scan_json_text_for_duplicate_keys(tc_args) is not None:
            return True
        strict_decoder = json.JSONDecoder(object_pairs_hook=_reject_duplicate_json_object_keys)
        pos = 0
        while True:
            brace_idx = tc_args.find("{", pos)
            if brace_idx < 0:
                break
            try:
                sub_obj, end_idx = strict_decoder.raw_decode(tc_args, brace_idx)
            except ValueError as sub_exc:
                if not isinstance(sub_exc, json.JSONDecodeError) and "Duplicate JSON object key" in str(sub_exc):
                    return True
                pos = brace_idx + 1
                continue
            if _has_duplicate_keys_in_args_obj(sub_obj, _depth + 1, _in_raw_wrapper=False):
                return True
            pos = max(brace_idx + 1, end_idx)
        return False
    if isinstance(parsed, str):
        return _has_duplicate_keys_in_json_arg_str(parsed, _depth + 1)
    return _has_duplicate_keys_in_args_obj(parsed, _depth + 1, _in_raw_wrapper=(not isinstance(parsed, Mapping)))


def _has_duplicate_keys_in_args_obj(obj: Any, _depth: int = 0, _in_raw_wrapper: bool = False) -> bool:
    if _depth > 16:
        return True
    if _in_raw_wrapper and isinstance(obj, str):
        return _has_duplicate_keys_in_json_arg_str(obj, _depth + 1)
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            child_raw = _in_raw_wrapper or (k in {"_raw", "_raw_nested"})
            if child_raw and isinstance(v, str):
                if _has_duplicate_keys_in_json_arg_str(v, _depth + 1):
                    return True
            elif isinstance(v, (Mapping, list, tuple)):
                if _has_duplicate_keys_in_args_obj(v, _depth + 1, _in_raw_wrapper=child_raw):
                    return True
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if _in_raw_wrapper and isinstance(item, str):
                if _has_duplicate_keys_in_json_arg_str(item, _depth + 1):
                    return True
            elif isinstance(item, (Mapping, list, tuple)):
                if _has_duplicate_keys_in_args_obj(item, _depth + 1, _in_raw_wrapper=_in_raw_wrapper):
                    return True
    return False


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if not raw_args:
        return {}
    if isinstance(raw_args, str):
        try:
            parsed = loads_json_strict_no_dup_keys(raw_args)
            return parsed if isinstance(parsed, dict) else {"_raw": parsed}
        except (json.JSONDecodeError, ValueError):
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


def _safe_lp_float(val: Any) -> float | None:
    if isinstance(val, (bool, str)) or val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def _contains_nonfinite_or_overflow_number(obj: Any, _depth: int = 0) -> bool:
    """Recursively check if any int/float in a JSON structure overflows float() or is non-finite (#14 P20-03)."""
    if _depth > 32:
        return True
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return False
    if isinstance(obj, (int, float)):
        try:
            v = float(obj)
        except (TypeError, ValueError, OverflowError):
            return True
        return not math.isfinite(v)
    if isinstance(obj, Mapping):
        return any(_contains_nonfinite_or_overflow_number(v, _depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_nonfinite_or_overflow_number(x, _depth + 1) for x in obj)
    return False


_VALID_CHAT_FINISH_REASONS: frozenset[str] = frozenset(
    {"stop", "length", "tool_calls", "content_filter", "function_call"}
)
_KNOWN_RAW_LOGPROB_KEYS: frozenset[str] = frozenset(
    {
        "logprobs",
        "logprob",
        "token",
        "tokens",
        "token_logprobs",
        "top_logprobs",
        "_extra_logprobs_containers",
        "_extra_logprobs_objects",
        "_conflicting_extra_logprobs",
    }
)


def _is_valid_finite_nonbool_num(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError, OverflowError):
        return False


def _is_valid_token_bytes_list(val: Any) -> bool:
    if val is None:
        return True
    if not isinstance(val, list):
        return False
    return all(isinstance(b, int) and not isinstance(b, bool) and 0 <= b <= 255 for b in val)


def _is_valid_top_logprobs_value(val: Any, *, require_token_logprob_obj: bool = False) -> bool:
    if val is None:
        return not require_token_logprob_obj
    if isinstance(val, Mapping):
        if require_token_logprob_obj or not val:
            return False
        return all(isinstance(k, str) and _is_valid_finite_nonbool_num(v) for k, v in val.items())
    if isinstance(val, list):
        for item in val:
            if not isinstance(item, Mapping) or not item:
                return False
            if require_token_logprob_obj or ("token" in item or "logprob" in item):
                if not isinstance(item.get("token"), str):
                    return False
                if not _is_valid_finite_nonbool_num(item.get("logprob")):
                    return False
                if "bytes" in item and not _is_valid_token_bytes_list(item.get("bytes")):
                    return False
            else:
                if not all(isinstance(k, str) and _is_valid_finite_nonbool_num(v) for k, v in item.items()):
                    return False
        return True
    return False


def _is_valid_logprobs_mapping(lp: Any) -> bool:
    if lp is None:
        return True
    if not isinstance(lp, Mapping):
        return False
    for seq_k in ("content", "refusal"):
        if seq_k in lp and lp.get(seq_k) is not None:
            lp_seq = lp.get(seq_k)
            if not isinstance(lp_seq, list):
                return False
            for entry in lp_seq:
                if not isinstance(entry, Mapping):
                    return False
                if not isinstance(entry.get("token"), str):
                    return False
                if not _is_valid_finite_nonbool_num(entry.get("logprob")):
                    return False
                if "bytes" in entry and not _is_valid_token_bytes_list(entry.get("bytes")):
                    return False
                if "top_logprobs" in entry and not _is_valid_top_logprobs_value(
                    entry.get("top_logprobs"), require_token_logprob_obj=True
                ):
                    return False
    if "token" in lp and lp.get("token") is not None and not isinstance(lp.get("token"), str):
        return False
    if "logprob" in lp and lp.get("logprob") is not None and not _is_valid_finite_nonbool_num(lp.get("logprob")):
        return False
    if "tokens" in lp and lp.get("tokens") is not None:
        toks = lp.get("tokens")
        if not isinstance(toks, list) or any(not isinstance(t, str) for t in toks):
            return False
    if "token_logprobs" in lp and lp.get("token_logprobs") is not None:
        tlps = lp.get("token_logprobs")
        if not isinstance(tlps, list) or any(
            (v is not None and not _is_valid_finite_nonbool_num(v)) for v in tlps
        ):
            return False
    if "top_logprobs" in lp and not _is_valid_top_logprobs_value(lp.get("top_logprobs")):
        return False
    return True


def _is_valid_usage_mapping(u: Any) -> bool:
    if u is None:
        return True
    if not isinstance(u, Mapping):
        return False
    if _contains_nonfinite_or_overflow_number(u):
        return False
    for uk in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if uk in u:
            uv = u.get(uk)
            if isinstance(uv, bool) or not isinstance(uv, int) or uv < 0 or uv > (1 << 62):
                return False
    from openai.types.completion_usage import CompletionUsage

    u_probe = dict(u)
    for req_uk in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if req_uk not in u_probe:
            u_probe[req_uk] = 0
    try:
        CompletionUsage.model_validate(u_probe, strict=True)
    except Exception:
        return False
    return True


_KNOWN_CHOICE_LOGPROB_KEYS: frozenset[str] = frozenset(
    {"logprobs", "logprob", "token", "tokens", "token_logprobs", "top_logprobs"}
)
_VALID_CHAT_COMPLETION_OBJECTS: frozenset[str] = frozenset({"chat.completion"})
_INTERNAL_WIRE_SENTINEL_KEYS: frozenset[str] = frozenset(
    {
        "_wire_json_parse_error",
        "_conflicting_extra_logprobs",
        "_extra_logprobs_objects",
        "_extra_logprobs_containers",
    }
)


def _contains_internal_wire_sentinel_key(obj: Any, *, allow_root: bool = False, _depth: int = 0) -> bool:
    """Recursively detect internal client sentinel keys anywhere in an untrusted wire/raw payload tree (#14 P28-03)."""
    if _depth > 64:
        return True
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str) and k in _INTERNAL_WIRE_SENTINEL_KEYS:
                if not (allow_root and _depth == 0):
                    return True
            if isinstance(v, (Mapping, list, tuple)):
                if _contains_internal_wire_sentinel_key(v, allow_root=allow_root, _depth=_depth + 1):
                    return True
        return False
    if isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, (Mapping, list, tuple)):
                if _contains_internal_wire_sentinel_key(item, allow_root=allow_root, _depth=_depth + 1):
                    return True
        return False
    return False


def _is_valid_lp_container_fields(
    cont: Mapping[str, Any],
    *,
    allowed_lp_keys: frozenset[str] = _KNOWN_CHOICE_LOGPROB_KEYS,
    check_unknown_keys: bool = True,
) -> bool:
    """Validate all standard & extra logprob fields uniformly on root, choice, and extra containers (#14 P24-03a/b)."""
    if check_unknown_keys:
        for rk in cont.keys():
            if isinstance(rk, str) and "logprob" in rk.lower() and rk not in allowed_lp_keys:
                return False
    if "logprobs" in cont and not _is_valid_logprobs_mapping(cont.get("logprobs")):
        return False
    if "token" in cont and cont.get("token") is not None and not isinstance(cont.get("token"), str):
        return False
    if "logprob" in cont and cont.get("logprob") is not None and not _is_valid_finite_nonbool_num(cont.get("logprob")):
        return False
    if "tokens" in cont and cont.get("tokens") is not None:
        toks = cont.get("tokens")
        if not isinstance(toks, list) or any(not isinstance(t, str) for t in toks):
            return False
    if "token_logprobs" in cont and cont.get("token_logprobs") is not None:
        tlps = cont.get("token_logprobs")
        if not isinstance(tlps, list) or any(
            (v is not None and not _is_valid_finite_nonbool_num(v)) for v in tlps
        ):
            return False
    if "top_logprobs" in cont and not _is_valid_top_logprobs_value(cont.get("top_logprobs")):
        return False
    return True


def _is_valid_embedded_choices(choices: Any, *, check_unknown_lp_keys: bool = True) -> bool:
    if not isinstance(choices, list) or not choices:
        return False
    from openai.types.chat.chat_completion import Choice

    n_ch = len(choices)
    seen_indices: set[int] = set()
    for ch in choices:
        if not isinstance(ch, Mapping):
            return False
        if any(k in ch for k in _INTERNAL_WIRE_SENTINEL_KEYS):
            return False
        idx_v = ch.get("index")
        if isinstance(idx_v, bool) or not isinstance(idx_v, int) or idx_v < 0 or idx_v >= n_ch or idx_v in seen_indices:
            return False
        seen_indices.add(idx_v)
        fr = ch.get("finish_reason")
        if fr is not None and (not isinstance(fr, str) or fr not in _VALID_CHAT_FINISH_REASONS):
            return False
        if not _is_valid_lp_container_fields(
            ch, allowed_lp_keys=_KNOWN_CHOICE_LOGPROB_KEYS, check_unknown_keys=check_unknown_lp_keys
        ):
            return False
        w_msg = ch.get("message")
        if isinstance(w_msg, Mapping):
            if any(k in w_msg for k in _INTERNAL_WIRE_SENTINEL_KEYS):
                return False
            if any(isinstance(mk, str) and "logprob" in mk.lower() for mk in w_msg.keys()):
                return False
            if "tool_calls" in w_msg and w_msg.get("tool_calls") is not None:
                w_tcs = w_msg.get("tool_calls")
                if not isinstance(w_tcs, list):
                    return False
                for tc_item in w_tcs:
                    if not isinstance(tc_item, Mapping):
                        return False
                    tc_id = tc_item.get("id")
                    if tc_id is not None and not isinstance(tc_id, str):
                        return False
                    if tc_item.get("type") != "function":
                        return False
                    tc_fn = tc_item.get("function")
                    if not isinstance(tc_fn, Mapping):
                        return False
                    if not isinstance(tc_fn.get("name"), str):
                        return False
                    tc_args = tc_fn.get("arguments")
                    if not isinstance(tc_args, (str, Mapping)):
                        return False
                    if isinstance(tc_args, str) and tc_args.strip():
                        if _has_duplicate_keys_in_json_arg_str(tc_args):
                            return False
                    elif isinstance(tc_args, Mapping):
                        if _has_duplicate_keys_in_args_obj(tc_args):
                            return False
        try:
            Choice.model_validate(dict(ch), strict=True)
        except Exception:
            return False
    return True


def has_malformed_raw_llm_payload(
    raw: Mapping[str, Any] | None,
    *,
    finish_reason: str | None = None,
    check_choice_unknown_lp_keys: bool = True,
    content: str | None = None,
) -> bool:
    """Detect wire-schema, overflow, or logprobs/usage/choices structural corruption on direct `LLMResponse.raw` (#14 P21-03/P22-03/P24-03)."""
    if finish_reason is not None:
        if not isinstance(finish_reason, str) or finish_reason not in _VALID_CHAT_FINISH_REASONS:
            return True
    if raw is None:
        return False
    if not isinstance(raw, Mapping):
        return True
    if raw.get("_wire_json_parse_error") or raw.get("_conflicting_extra_logprobs"):
        return True
    if _contains_nonfinite_or_overflow_number(raw):
        return True
    if "id" in raw and not isinstance(raw.get("id"), str):
        return True
    if "created" in raw:
        cr_v = raw.get("created")
        if isinstance(cr_v, bool) or not isinstance(cr_v, int):
            return True
    if "object" in raw:
        obj_v = raw.get("object")
        if not isinstance(obj_v, str) or obj_v not in _VALID_CHAT_COMPLETION_OBJECTS:
            return True
    if "model" in raw:
        mod_v = raw.get("model")
        if not isinstance(mod_v, str) or not mod_v.strip():
            return True
    if "system_fingerprint" in raw:
        sf_v = raw.get("system_fingerprint")
        if sf_v is not None and not isinstance(sf_v, str):
            return True
    if "service_tier" in raw:
        st_v = raw.get("service_tier")
        if st_v is not None and not isinstance(st_v, str):
            return True
    if "finish_reason" in raw and raw.get("finish_reason") is not None:
        r_fr = raw.get("finish_reason")
        if not isinstance(r_fr, str) or r_fr not in _VALID_CHAT_FINISH_REASONS:
            return True
    if "usage" in raw and not _is_valid_usage_mapping(raw.get("usage")):
        return True
    if "choices" in raw:
        # An external OpenAI `chat.completion` wire object MUST NEVER carry internal client sentinel keys at any depth (#14 P27-03/P28-03)!
        if _contains_internal_wire_sentinel_key(raw, allow_root=False):
            return True
        if not _is_valid_embedded_choices(raw.get("choices"), check_unknown_lp_keys=check_choice_unknown_lp_keys):
            return True
        if content is not None:
            w_chs = raw.get("choices")
            if isinstance(w_chs, list) and w_chs and isinstance(w_chs[0], Mapping):
                w_m0 = w_chs[0].get("message")
                if isinstance(w_m0, Mapping):
                    raw_c0 = w_m0.get("content")
                    if (raw_c0 if isinstance(raw_c0, str) else "") != content:
                        return True
        from openai.types.chat import ChatCompletion

        strict_probe_d: dict[str, Any] = dict(raw)
        if isinstance(strict_probe_d.get("metadata"), Mapping) and (
            "weight_versions" in strict_probe_d["metadata"]
            or "weight_version" in strict_probe_d["metadata"]
        ):
            # SGLang attaches non-string `metadata.weight_versions: list[dict]`, which breaks openai>=3.x `ChatCompletion.metadata: dict[str, str]`.
            strict_probe_d.pop("metadata", None)
        w_usage_d = raw.get("usage")
        if isinstance(w_usage_d, Mapping):
            u_probe_d = dict(w_usage_d)
            for _req_uk in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if _req_uk not in u_probe_d:
                    u_probe_d[_req_uk] = 0
            strict_probe_d["usage"] = u_probe_d
        try:
            ChatCompletion.model_validate(strict_probe_d, strict=True)
        except Exception:
            return True
    elif _contains_internal_wire_sentinel_key(raw, allow_root=True):
        return True

    if not _is_valid_lp_container_fields(raw, allowed_lp_keys=_KNOWN_RAW_LOGPROB_KEYS):
        return True
    if "_extra_logprobs_containers" in raw:
        ex_c = raw.get("_extra_logprobs_containers")
        if not isinstance(ex_c, list) or any(
            (not isinstance(item, Mapping) or not _is_valid_lp_container_fields(item, allowed_lp_keys=_KNOWN_CHOICE_LOGPROB_KEYS))
            for item in ex_c
        ):
            return True
    if "_extra_logprobs_objects" in raw:
        ex_o = raw.get("_extra_logprobs_objects")
        if not isinstance(ex_o, list) or any(not _is_valid_logprobs_mapping(item) for item in ex_o):
            return True
    return False


def _collect_extra_lp_from_mapping(m: Mapping[str, Any]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for k, v in m.items():
        ks = str(k)
        if ks in _EXTRA_LOGPROB_KEYS or ("logprob" in ks.lower() and ks != "logprobs"):
            found[ks] = v
    return found


def normalize_raw_chat_completion_payload(
    raw: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    """Normalize an embedded OpenAI `chat.completion` dict identically to HTTP `OpenAICompatAsyncClient` (#14 P26-03).

    Ensures Direct `LLMResponse.raw` with `choices[0].logprobs` (with or without a root `logprobs` copy)
    produces the exact same normalized `logprobs`, `_extra_logprobs_containers`, and `_extra_logprobs_objects`
    structure as HTTP wire parsing without mutating `raw` or introducing literal-dict conflict poisoning.
    """
    if not isinstance(raw, Mapping) or "choices" not in raw:
        return raw
    if _contains_internal_wire_sentinel_key(raw, allow_root=False) or has_malformed_raw_llm_payload(
        raw, check_choice_unknown_lp_keys=False
    ):
        return {
            "model": raw.get("model"),
            "finish_reason": "error",
            "usage": raw.get("usage"),
            "logprobs": None,
            "_wire_json_parse_error": True,
        }
    w_choices = raw.get("choices")
    if not (isinstance(w_choices, list) and w_choices and isinstance(w_choices[0], Mapping)):
        return raw
    wire_choice = w_choices[0]
    lp_serialized = wire_choice.get("logprobs")
    norm_payload: dict[str, Any] = {
        "model": raw.get("model"),
        "finish_reason": (
            raw.get("finish_reason")
            if raw.get("finish_reason") is not None
            else wire_choice.get("finish_reason", "stop")
        ),
        "usage": raw.get("usage"),
        "logprobs": lp_serialized,
    }
    for _passthrough_k in ("_wire_json_parse_error", "_conflicting_extra_logprobs"):
        if _passthrough_k in raw:
            norm_payload[_passthrough_k] = raw[_passthrough_k]

    _INTERNAL_LP_META = frozenset(
        {"_extra_logprobs_containers", "_extra_logprobs_objects", "_conflicting_extra_logprobs"}
    )
    c_lp_fields = _collect_extra_lp_from_mapping(wire_choice)
    r_lp_fields = {
        k: v for k, v in _collect_extra_lp_from_mapping(raw).items() if k not in _INTERNAL_LP_META
    }
    extra_choice_lp_containers: list[dict[str, Any]] = []
    for other_ch in w_choices[1:]:
        if isinstance(other_ch, Mapping):
            o_lp = _collect_extra_lp_from_mapping(other_ch)
            if o_lp:
                extra_choice_lp_containers.append(o_lp)

    extra_lp_objs: list[Any] = []
    if "logprobs" in raw and raw.get("logprobs") is not None:
        extra_lp_objs.append(raw.get("logprobs"))

    _RESERVED_RAW_KEYS = frozenset({"model", "finish_reason", "usage", "logprobs"})
    for _ek in _EXTRA_LOGPROB_KEYS:
        if _ek in c_lp_fields:
            norm_payload[_ek] = c_lp_fields[_ek]
        elif _ek in r_lp_fields:
            norm_payload[_ek] = r_lp_fields[_ek]
    for _src_map in (c_lp_fields, r_lp_fields):
        for _k, _v in _src_map.items():
            if _k not in _RESERVED_RAW_KEYS and _k not in norm_payload:
                norm_payload[_k] = _v

    existing_containers = raw.get("_extra_logprobs_containers")
    extra_containers: list[Any] = list(existing_containers) if isinstance(existing_containers, list) else []
    extra_containers.extend(d for d in (c_lp_fields, r_lp_fields, *extra_choice_lp_containers) if d)
    if extra_containers:
        norm_payload["_extra_logprobs_containers"] = extra_containers

    existing_objs = raw.get("_extra_logprobs_objects")
    all_extra_lp_objs: list[Any] = list(existing_objs) if isinstance(existing_objs, list) else []
    all_extra_lp_objs.extend(extra_lp_objs)
    if all_extra_lp_objs:
        if lp_serialized is None and len(all_extra_lp_objs) == 1:
            norm_payload["logprobs"] = all_extra_lp_objs[0]
        else:
            norm_payload["_extra_logprobs_objects"] = all_extra_lp_objs

    return norm_payload


def _serialize_logprobs(lp_obj: Any) -> Any:
    """Convert OpenAI/SGLang `choice.logprobs` object into a plain JSON-serializable dict preserving all `model_extra` fields (#14 P12-08/P13-07)."""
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
                            raw_tops = getattr(raw_item, "top_logprobs", None)
                            dumped_tops = dumped_item.get("top_logprobs")
                            if isinstance(raw_tops, list) and isinstance(dumped_tops, list):
                                for raw_top, dumped_top in zip(raw_tops, dumped_tops):
                                    if isinstance(dumped_top, dict):
                                        _merge_model_extra(raw_top, dumped_top)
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
                "logprob": _safe_lp_float(getattr(top, "logprob", 0.0)),
            }
            _merge_model_extra(top, top_d)
            top_list.append(top_d)
        item_d: dict[str, Any] = {
            "token": getattr(item, "token", ""),
            "logprob": _safe_lp_float(getattr(item, "logprob", 0.0)),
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
        used_raw_http_response = False
        wire_json_parse_error = False
        raw_wire_json: Mapping[str, Any] | None = None
        wire_choice: Mapping[str, Any] | None = None

        def _extract_safe_usage_stats(raw_u: Any) -> UsageStats:
            if not isinstance(raw_u, Mapping):
                return UsageStats()
            pt_raw = raw_u.get("prompt_tokens")
            ct_raw = raw_u.get("completion_tokens")
            pt = pt_raw if (isinstance(pt_raw, int) and not isinstance(pt_raw, bool) and pt_raw >= 0) else 0
            ct = ct_raw if (isinstance(ct_raw, int) and not isinstance(ct_raw, bool) and ct_raw >= 0) else 0
            return UsageStats.from_counts(pt, ct)

        def _fail_closed_wire_response(lat_ms: float, *, raw_usage: Any = None) -> LLMResponse:
            return LLMResponse(
                content="",
                tool_calls=(),
                usage=_extract_safe_usage_stats(raw_usage),
                finish_reason="error",
                model=self.config.model,
                latency_ms=lat_ms,
                raw={
                    "model": self.config.model,
                    "finish_reason": "error",
                    "usage": raw_usage,
                    "logprobs": None,
                    "_wire_json_parse_error": True,
                },
            )

        def _validate_wire_chat_completion_schema(
            parsed_obj: Any,
        ) -> tuple[Mapping[str, Any], Mapping[str, Any], bool]:
            """Strict inner wire schema validation rejecting malformed HTTP 2xx bodies (#14 P19-05/P20-03).

            Returns `(parsed_obj, choice_0, has_field_violation)`.
            Fatal structural errors on `choices[0]` raise `ValueError`; non-fatal field-level violations
            (e.g. invalid `choices[1]`, `choices[0].index`, `message.role`, `usage.*` non-int/negative,
            overflowing/non-finite logprob numbers, duplicate keys in `tool_calls[].function.arguments`)
            return `has_field_violation=True` so raw uncoerced `usage` is preserved while setting
            `_wire_json_parse_error=True` across ALL consumers!
            """
            if not isinstance(parsed_obj, Mapping):
                raise ValueError("HTTP wire JSON root must be an object")
            w_choices = parsed_obj.get("choices")
            if not (isinstance(w_choices, list) and w_choices and isinstance(w_choices[0], Mapping)):
                raise ValueError("HTTP wire JSON missing valid choices[0] object")

            field_violation = False
            if has_malformed_raw_llm_payload(parsed_obj, check_choice_unknown_lp_keys=False):
                field_violation = True
            w_model = parsed_obj.get("model")
            if not isinstance(w_model, str) or not w_model.strip():
                field_violation = True
            if "finish_reason" in parsed_obj and parsed_obj.get("finish_reason") is not None:
                r_fr = parsed_obj.get("finish_reason")
                if not isinstance(r_fr, str) or r_fr not in _VALID_CHAT_FINISH_REASONS:
                    field_violation = True
            n_w_ch = len(w_choices)
            seen_w_indices: set[int] = set()
            for ch_idx, w_ch in enumerate(w_choices):
                if not isinstance(w_ch, Mapping):
                    if ch_idx == 0:
                        raise ValueError("HTTP wire JSON choices[0] must be an object")
                    field_violation = True
                    continue
                if "index" not in w_ch or w_ch.get("index") is None:
                    field_violation = True
                else:
                    idx_v = w_ch.get("index")
                    if isinstance(idx_v, bool) or not isinstance(idx_v, int) or idx_v < 0 or idx_v >= n_w_ch or idx_v in seen_w_indices:
                        field_violation = True
                    else:
                        seen_w_indices.add(idx_v)
                w_finish = w_ch.get("finish_reason")
                if w_finish is not None and not isinstance(w_finish, str):
                    if ch_idx == 0:
                        raise ValueError("HTTP wire JSON choices[0].finish_reason must be str or null")
                    field_violation = True
                w_msg = w_ch.get("message")
                if not isinstance(w_msg, Mapping):
                    if ch_idx == 0:
                        raise ValueError("HTTP wire JSON choices[0].message must be an object")
                    field_violation = True
                    continue
                if "role" in w_msg and w_msg.get("role") is not None and not isinstance(w_msg.get("role"), str):
                    field_violation = True
                w_content = w_msg.get("content")
                if w_content is not None and not isinstance(w_content, str):
                    if ch_idx == 0:
                        raise ValueError("HTTP wire JSON choices[0].message.content must be str or null")
                    field_violation = True
                w_tcs = w_msg.get("tool_calls")
                if w_tcs is not None:
                    if not isinstance(w_tcs, list):
                        if ch_idx == 0:
                            raise ValueError("HTTP wire JSON choices[0].message.tool_calls must be list or null")
                        field_violation = True
                    else:
                        for tc_item in w_tcs:
                            if not isinstance(tc_item, Mapping):
                                if ch_idx == 0:
                                    raise ValueError("HTTP wire JSON tool_calls entry must be an object")
                                field_violation = True
                                continue
                            tc_id = tc_item.get("id")
                            if tc_id is not None and not isinstance(tc_id, str):
                                if ch_idx == 0:
                                    raise ValueError("HTTP wire JSON tool_calls[].id must be str or null")
                                field_violation = True
                            if tc_item.get("type") != "function":
                                if ch_idx == 0:
                                    raise ValueError("HTTP wire JSON tool_calls[].type must be 'function'")
                                field_violation = True
                                continue
                            tc_fn = tc_item.get("function")
                            if not isinstance(tc_fn, Mapping):
                                if ch_idx == 0:
                                    raise ValueError("HTTP wire JSON tool_calls[].function must be an object")
                                field_violation = True
                                continue
                            if not isinstance(tc_fn.get("name"), str):
                                if ch_idx == 0:
                                    raise ValueError("HTTP wire JSON tool_calls[].function.name must be str")
                                field_violation = True
                            tc_args = tc_fn.get("arguments")
                            if not isinstance(tc_args, (str, Mapping)):
                                if ch_idx == 0:
                                    raise ValueError("HTTP wire JSON tool_calls[].function.arguments must be str or object")
                                field_violation = True
                            elif isinstance(tc_args, str) and tc_args.strip():
                                if _has_duplicate_keys_in_json_arg_str(tc_args):
                                    field_violation = True
                            elif isinstance(tc_args, Mapping):
                                if _has_duplicate_keys_in_args_obj(tc_args):
                                    field_violation = True
                if any(isinstance(mk, str) and "logprob" in mk.lower() for mk in w_msg.keys()):
                    field_violation = True
                if _contains_nonfinite_or_overflow_number(w_ch.get("logprobs")):
                    field_violation = True
                if not _is_valid_lp_container_fields(
                    w_ch, allowed_lp_keys=_KNOWN_CHOICE_LOGPROB_KEYS, check_unknown_keys=False
                ):
                    field_violation = True

            if not _is_valid_lp_container_fields(parsed_obj, allowed_lp_keys=_KNOWN_RAW_LOGPROB_KEYS):
                field_violation = True

            w_usage = parsed_obj.get("usage")
            if w_usage is not None:
                if not isinstance(w_usage, Mapping):
                    raise ValueError("HTTP wire JSON usage must be an object or null")
                if not _is_valid_usage_mapping(w_usage):
                    field_violation = True
                for _uk, _uv in w_usage.items():
                    if _uk in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        if isinstance(_uv, bool) or not isinstance(_uv, int) or _uv < 0:
                            field_violation = True
                    elif _contains_nonfinite_or_overflow_number(_uv):
                        field_violation = True

            from openai.types.chat import ChatCompletion

            # Validate full strict OpenAI ChatCompletion schema while still accepting legitimate
            # partial `usage` dicts (e.g. `{"prompt_tokens": 5}`) emitted by OpenAI-compatible servers (#14 P16-05/P21-03).
            strict_probe: dict[str, Any] = dict(parsed_obj)
            if isinstance(strict_probe.get("metadata"), Mapping) and (
                "weight_versions" in strict_probe["metadata"]
                or "weight_version" in strict_probe["metadata"]
            ):
                # SGLang attaches non-string `metadata.weight_versions: list[dict]`, which breaks openai>=3.x `ChatCompletion.metadata: dict[str, str]`.
                strict_probe.pop("metadata", None)
            if isinstance(w_usage, Mapping):
                u_probe = dict(w_usage)
                for _req_uk in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    if _req_uk not in u_probe:
                        u_probe[_req_uk] = 0
                strict_probe["usage"] = u_probe
            try:
                ChatCompletion.model_validate(strict_probe, strict=True)
            except Exception:
                field_violation = True
            return parsed_obj, w_choices[0], field_violation

        completions_api = client.chat.completions
        if hasattr(completions_api, "with_raw_response"):
            # Capture exact uncoerced raw HTTP JSON bytes BEFORE Pydantic deserialization so UTF-8,
            # UTF-8 BOM (`utf-8-sig`), UTF-16/UTF-32 wire payloads NEVER silently coerce types via SDK
            # (`true -> 1`, `"1" -> 1`, `1.0 -> 1`), reject duplicate JSON keys at any depth, enforce
            # strict `ChatCompletion.model_validate(..., strict=True)`, preserve valid `usage` on failure,
            # and fail closed cleanly without crashing on corrupt/malformed 2xx HTTP bodies (#14 P16-05..P21-03)!
            used_raw_http_response = True
            api_raw_resp = await completions_api.with_raw_response.create(**kwargs)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            decoded_raw_usage: Any = None
            try:
                raw_http_content = getattr(api_raw_resp.http_response, "content", None)
                if not isinstance(raw_http_content, (bytes, bytearray, memoryview)):
                    raise ValueError("HTTP response missing raw bytes content")
                parsed_wire = loads_json_strict_no_dup_keys(raw_http_content)
                if isinstance(parsed_wire, Mapping) and isinstance(parsed_wire.get("usage"), Mapping):
                    decoded_raw_usage = parsed_wire.get("usage")
                raw_wire_json, wire_choice, wire_field_violation = _validate_wire_chat_completion_schema(parsed_wire)
                if wire_field_violation:
                    wire_json_parse_error = True
            except Exception:
                return _fail_closed_wire_response(latency_ms, raw_usage=decoded_raw_usage)
            try:
                resp = api_raw_resp.parse()
                resp_choices = getattr(resp, "choices", None)
                if not isinstance(resp_choices, list) or not resp_choices:
                    raise ValueError("Parsed response missing choices[0]")
                choice = resp_choices[0]
                msg = getattr(choice, "message", None)
                if msg is None:
                    raise ValueError("Parsed choices[0] missing message")
            except Exception:
                preserved_usage = (
                    raw_wire_json.get("usage")
                    if isinstance(raw_wire_json, Mapping)
                    else decoded_raw_usage
                )
                return _fail_closed_wire_response(latency_ms, raw_usage=preserved_usage)
        else:
            resp = await completions_api.create(**kwargs)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            resp_choices = getattr(resp, "choices", None)
            if not isinstance(resp_choices, list) or not resp_choices:
                return _fail_closed_wire_response(latency_ms)
            choice = resp_choices[0]
            msg = getattr(choice, "message", None)
            if msg is None:
                return _fail_closed_wire_response(latency_ms)

        raw_msg_content = getattr(msg, "content", None)
        if raw_msg_content is not None and not isinstance(raw_msg_content, str):
            return _fail_closed_wire_response(latency_ms)
        content = raw_msg_content or ""
        parsed_calls: list[ToolCall] = []
        resp_uid = uuid.uuid4().hex[:12]
        raw_tcs_obj = getattr(msg, "tool_calls", None)
        if raw_tcs_obj is not None and not isinstance(raw_tcs_obj, (list, tuple)):
            return _fail_closed_wire_response(latency_ms)
        for idx, tc in enumerate(raw_tcs_obj or ()):
            if tc is None:
                return _fail_closed_wire_response(latency_ms)
            fn = getattr(tc, "function", None)
            if fn is None:
                return _fail_closed_wire_response(latency_ms)
            fn_name = getattr(fn, "name", None)
            if not isinstance(fn_name, str):
                return _fail_closed_wire_response(latency_ms)
            raw_args = getattr(fn, "arguments", "")
            if not isinstance(raw_args, (str, Mapping)):
                return _fail_closed_wire_response(latency_ms)
            raw_id_obj = getattr(tc, "id", None)
            if raw_id_obj is not None and not isinstance(raw_id_obj, str):
                return _fail_closed_wire_response(latency_ms)
            raw_id = (raw_id_obj or "").strip()
            # ALWAYS assign a unique per-response call_id, keeping server raw ID separately (#23)!
            safe_id = f"tc_{resp_uid}_{idx}"
            parsed_calls.append(
                ToolCall(
                    call_id=safe_id,
                    name=fn_name,
                    arguments=_parse_tool_arguments(raw_args),
                    raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
                    raw_server_call_id=raw_id or None,
                )
            )

        raw_usage_payload: Any = None
        if used_raw_http_response:
            # NEVER fall back to Pydantic-coerced `resp.usage` when raw HTTP JSON failed to decode (#14 P17-05)!
            raw_usage_payload = raw_wire_json.get("usage") if raw_wire_json is not None else None
        else:
            usage_obj = getattr(resp, "usage", None)
            if usage_obj is not None:
                if isinstance(usage_obj, Mapping):
                    raw_usage_payload = dict(usage_obj)
                else:
                    raw_usage_payload = {}
                    fields_set = getattr(usage_obj, "model_fields_set", None)
                    if isinstance(fields_set, (set, frozenset)) and fields_set:
                        for _uk in fields_set:
                            if hasattr(usage_obj, _uk):
                                raw_usage_payload[str(_uk)] = getattr(usage_obj, _uk)
                    else:
                        for _uk in ("prompt_tokens", "completion_tokens", "total_tokens"):
                            if hasattr(usage_obj, _uk):
                                raw_usage_payload[_uk] = getattr(usage_obj, _uk)
                    _merge_model_extra(usage_obj, raw_usage_payload)

        def _safe_usage_int(val: Any) -> int:
            if val is None or isinstance(val, bool):
                return 0
            if isinstance(val, float) and not math.isfinite(val):
                return 0
            try:
                return max(0, int(val))
            except (TypeError, ValueError, OverflowError):
                return 0

        usage = UsageStats.from_counts(
            prompt_tokens=_safe_usage_int(
                raw_usage_payload.get("prompt_tokens") if isinstance(raw_usage_payload, Mapping) else 0
            ),
            completion_tokens=_safe_usage_int(
                raw_usage_payload.get("completion_tokens") if isinstance(raw_usage_payload, Mapping) else 0
            ),
        )
        if used_raw_http_response:
            # NEVER fall back to Pydantic-coerced `choice.logprobs` when raw HTTP JSON failed to decode (#14 P17-05)!
            lp_serialized = wire_choice.get("logprobs") if wire_choice is not None else None
        else:
            lp_serialized = _serialize_logprobs(getattr(choice, "logprobs", None))

        raw_payload: dict[str, Any] = {
            "model": getattr(resp, "model", self.config.model) or self.config.model,
            "finish_reason": getattr(choice, "finish_reason", "stop") or "stop",
            # Preserve exact uncoerced raw wire HTTP JSON `usage` (`None` when omitted by server; #14 P15-05/P16-05).
            "usage": raw_usage_payload,
            # Always emit the `logprobs` key (dict or None) so downstream strict
            # logprob consumers fail closed when a server omits logprobs (#14).
            "logprobs": lp_serialized,
        }
        if wire_json_parse_error:
            return LLMResponse(
                content="",
                tool_calls=(),
                usage=usage,
                finish_reason="error",
                model=raw_payload["model"],
                latency_ms=latency_ms,
                raw={
                    "model": raw_payload["model"],
                    "finish_reason": "error",
                    "usage": raw_usage_payload,
                    "logprobs": None,
                    "_wire_json_parse_error": True,
                },
            )

        # Unified Direct/HTTP normalization on valid raw HTTP wire JSON (`#14 P27-03`)!
        if used_raw_http_response and raw_wire_json is not None:
            norm_http = normalize_raw_chat_completion_payload(raw_wire_json)
            if isinstance(norm_http, Mapping):
                raw_payload = dict(norm_http)
                raw_payload["model"] = raw_payload.get("model") or getattr(resp, "model", self.config.model) or self.config.model
                raw_payload["finish_reason"] = raw_payload.get("finish_reason") or "stop"
                raw_payload["usage"] = raw_usage_payload
            return LLMResponse(
                content=content,
                tool_calls=tuple(parsed_calls),
                usage=usage,
                finish_reason=str(raw_payload["finish_reason"]),
                model=str(raw_payload["model"]),
                latency_ms=latency_ms,
                raw=raw_payload,
            )

        # Preserve ALL extra choice-level and response-level logprob fields directly from raw wire JSON
        # (NEVER fall back to Pydantic `model_extra` when raw HTTP decoding failed; #14 P12-08/P13-07/P16-05/P17-05)!
        def _collect_extra_lp_from_mapping(m: Mapping[str, Any]) -> dict[str, Any]:
            found: dict[str, Any] = {}
            for k, v in m.items():
                ks = str(k)
                if ks in _EXTRA_LOGPROB_KEYS or ("logprob" in ks.lower() and ks != "logprobs"):
                    found[ks] = v
            return found

        extra_choice_lp_containers: list[dict[str, Any]] = []
        if used_raw_http_response:
            if raw_wire_json is not None and wire_choice is not None:
                c_lp_fields = _collect_extra_lp_from_mapping(wire_choice)
                r_lp_fields = _collect_extra_lp_from_mapping(raw_wire_json)
                wire_all_ch = raw_wire_json.get("choices")
                if isinstance(wire_all_ch, list):
                    for other_ch in wire_all_ch[1:]:
                        if isinstance(other_ch, Mapping):
                            o_lp = _collect_extra_lp_from_mapping(other_ch)
                            if o_lp:
                                extra_choice_lp_containers.append(o_lp)
                extra_lp_objs: list[Any] = []
                if "logprobs" in raw_wire_json and raw_wire_json.get("logprobs") is not None:
                    extra_lp_objs.append(raw_wire_json.get("logprobs"))
            else:
                c_lp_fields = {}
                r_lp_fields = {}
                extra_lp_objs = []
        else:
            choice_extra_map = getattr(choice, "model_extra", None)
            choice_extras_raw: Mapping[str, Any] = choice_extra_map if isinstance(choice_extra_map, Mapping) else {}
            resp_extra_map = getattr(resp, "model_extra", None)
            resp_extras_raw: Mapping[str, Any] = resp_extra_map if isinstance(resp_extra_map, Mapping) else {}

            def _collect_extra_lp_fields(obj: Any, extra_map: Mapping[str, Any]) -> dict[str, Any]:
                found = _collect_extra_lp_from_mapping(extra_map)
                for _ek in _EXTRA_LOGPROB_KEYS:
                    if _ek not in found and hasattr(obj, _ek):
                        attr_v = getattr(obj, _ek)
                        if not callable(attr_v):
                            found[_ek] = attr_v
                return found

            c_lp_fields = _collect_extra_lp_fields(choice, choice_extras_raw)
            r_lp_fields = _collect_extra_lp_fields(resp, resp_extras_raw)
            extra_lp_objs = []
            if "logprobs" in choice_extras_raw:
                extra_lp_objs.append(_serialize_logprobs(choice_extras_raw["logprobs"]))
            if "logprobs" in resp_extras_raw:
                extra_lp_objs.append(_serialize_logprobs(resp_extras_raw["logprobs"]))
            elif hasattr(resp, "logprobs"):
                resp_lp_attr = getattr(resp, "logprobs")
                if not callable(resp_lp_attr) and resp_lp_attr is not None:
                    extra_lp_objs.append(_serialize_logprobs(resp_lp_attr))

        # Keep backward-compatible top-level population for extra logprob keys (choice preferred if both exist)
        _RESERVED_RAW_KEYS = frozenset({"model", "finish_reason", "usage", "logprobs"})
        for _ek in _EXTRA_LOGPROB_KEYS:
            if _ek in c_lp_fields:
                raw_payload[_ek] = c_lp_fields[_ek]
            elif _ek in r_lp_fields:
                raw_payload[_ek] = r_lp_fields[_ek]
        for _src_map in (c_lp_fields, r_lp_fields):
            for _k, _v in _src_map.items():
                if _k not in _RESERVED_RAW_KEYS and _k not in raw_payload:
                    raw_payload[_k] = _v

        extra_containers = [d for d in (c_lp_fields, r_lp_fields, *extra_choice_lp_containers) if d]
        if extra_containers:
            raw_payload["_extra_logprobs_containers"] = extra_containers

        if extra_lp_objs:
            if lp_serialized is None and len(extra_lp_objs) == 1:
                raw_payload["logprobs"] = extra_lp_objs[0]
            else:
                raw_payload["_extra_logprobs_objects"] = extra_lp_objs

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
