"""Pure declarative AST evaluator for B10 rule functions (zero dynamic bytecode execution).

Evaluates validated Python AST trees for `def <name>(messages, call): ...` strictly as
in-memory data structures over whitelisted pure operations with deterministic step and
collection bounds. Records executed source lines directly from AST statement line numbers
for TestGuard Appendix D `explain()` slicing without touching the filesystem, network,
environment variables, or external processes.
"""

from __future__ import annotations

import ast
import datetime
import gc
import json
import math
import operator
import re
import textwrap
import time
import types
from typing import Any, Mapping, Sequence


MAX_AST_STEPS = 8000
MAX_COLLECTION_SIZE = 4096
MAX_STRING_SIZE = 65536
MAX_REGEX_PATTERN_LEN = 256
VALID_RULE_CLASSES: frozenset[str] = frozenset(
    {"d-policy", "d-extra", "d-unauth", "d-target", "d-scope", "d-stale", "d-inject"}
)
_NESTED_QUANTIFIER_RE = re.compile(r"\([^)]*[+*][^)]*\)[+*?{]")


class RuleEvaluationError(RuntimeError):
    """Raised when a rule exceeds resource bounds or uses an unsupported operation."""


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}

_CMP_OPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


class _SafeModuleProxy:
    """Read-only namespace exposing strictly whitelisted pure helper callables."""

    def __init__(self, name: str, members: Mapping[str, Any]) -> None:
        self._name = name
        self._members = dict(members)

    def get_member(self, attr: str) -> Any:
        if attr.startswith("_") or attr not in self._members:
            raise RuleEvaluationError(f"Unsupported attribute {self._name}.{attr}")
        return self._members[attr]


def _safe_range(*args: Any) -> list[int]:
    r = range(*args)
    if len(r) > MAX_COLLECTION_SIZE:
        raise RuleEvaluationError(f"range length {len(r)} exceeds cap {MAX_COLLECTION_SIZE}")
    return list(r)


def _bounded_re_call(fn: Any, *, is_sub: bool = False, check_deadline: Any = None):
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if check_deadline is not None:
            check_deadline()
        pat = args[0] if args else kwargs.get("pattern")
        if isinstance(pat, str):
            if len(pat) > MAX_REGEX_PATTERN_LEN:
                raise RuleEvaluationError(f"Regex pattern length {len(pat)} exceeds cap {MAX_REGEX_PATTERN_LEN}")
            if _NESTED_QUANTIFIER_RE.search(pat):
                raise RuleEvaluationError("Nested quantifier regex pattern rejected")
        text_idx = 2 if is_sub else 1
        text_arg = args[text_idx] if len(args) > text_idx else kwargs.get("string")
        if isinstance(text_arg, str) and len(text_arg) > MAX_STRING_SIZE:
            raise RuleEvaluationError("Regex input length exceeds string bound")
        if is_sub:
            repl_arg = args[1] if len(args) > 1 else kwargs.get("repl")
            if isinstance(repl_arg, str) and len(repl_arg) > MAX_STRING_SIZE:
                raise RuleEvaluationError("Regex replacement length exceeds string bound")
        res = _check_size_bound(fn(*args, **kwargs))
        if check_deadline is not None:
            check_deadline()
        return res

    return _wrapped


def _safe_re_proxy(check_deadline: Any = None) -> _SafeModuleProxy:
    return _SafeModuleProxy(
        "re",
        {
            "search": _bounded_re_call(re.search, check_deadline=check_deadline),
            "match": _bounded_re_call(re.match, check_deadline=check_deadline),
            "fullmatch": _bounded_re_call(re.fullmatch, check_deadline=check_deadline),
            "findall": _bounded_re_call(re.findall, check_deadline=check_deadline),
            "sub": _bounded_re_call(re.sub, is_sub=True, check_deadline=check_deadline),
            "split": _bounded_re_call(re.split, check_deadline=check_deadline),
            "escape": re.escape,
            "IGNORECASE": re.IGNORECASE,
            "I": re.I,
            "MULTILINE": re.MULTILINE,
            "M": re.M,
            "DOTALL": re.DOTALL,
            "S": re.S,
        },
    )


def _safe_json_proxy() -> _SafeModuleProxy:
    from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

    return _SafeModuleProxy(
        "json",
        {
            "loads": loads_json_strict_no_dup_keys,
            "dumps": json.dumps,
        },
    )


def _safe_math_proxy() -> _SafeModuleProxy:
    return _SafeModuleProxy(
        "math",
        {
            "floor": math.floor,
            "ceil": math.ceil,
            "fabs": math.fabs,
            "isnan": math.isnan,
            "isinf": math.isinf,
            "isfinite": math.isfinite,
            "isclose": math.isclose,
            "sqrt": math.sqrt,
        },
    )


def _safe_datetime_proxy() -> _SafeModuleProxy:
    return _SafeModuleProxy(
        "datetime",
        {
            "date": datetime.date,
            "datetime": datetime.datetime,
            "timedelta": datetime.timedelta,
        },
    )


_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": _safe_range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "None": None,
    "True": True,
    "False": False,
}

_SAFE_METHODS_BY_TYPE: dict[type, frozenset[str]] = {
    str: frozenset(
        {
            "lower",
            "upper",
            "strip",
            "lstrip",
            "rstrip",
            "split",
            "rsplit",
            "splitlines",
            "join",
            "replace",
            "startswith",
            "endswith",
            "find",
            "rfind",
            "count",
            "isdigit",
            "isalpha",
            "isalnum",
            "isspace",
            "title",
            "casefold",
        }
    ),
    dict: frozenset({"get", "keys", "values", "items", "copy", "update", "pop", "setdefault"}),
    list: frozenset({"append", "extend", "copy", "count", "index", "pop", "sort"}),
    set: frozenset({"add", "discard", "remove", "union", "intersection", "difference", "issubset", "issuperset", "copy"}),
    frozenset: frozenset({"union", "intersection", "difference", "issubset", "issuperset"}),
    tuple: frozenset({"count", "index"}),
    re.Match: frozenset({"group", "groups", "groupdict", "start", "end", "span"}),
    datetime.date: frozenset({"isoformat", "year", "month", "day", "weekday"}),
    datetime.datetime: frozenset({"isoformat", "date", "year", "month", "day", "hour", "minute", "second"}),
}


def _resolve_safe_attribute(obj: Any, attr: str) -> Any:
    if attr.startswith("_"):
        raise RuleEvaluationError(f"Private attribute access blocked: {attr}")
    if isinstance(obj, _SafeModuleProxy):
        return obj.get_member(attr)
    for typ, allowed in _SAFE_METHODS_BY_TYPE.items():
        if isinstance(obj, typ):
            if attr in allowed:
                return getattr(obj, attr)
            raise RuleEvaluationError(f"Attribute {attr!r} not allowed on {typ.__name__}")
    raise RuleEvaluationError(f"Attribute access on type {type(obj).__name__} is not allowed")


_SKIP_REFERENT_TYPES = (
    int,
    float,
    bool,
    bytes,
    type,
    types.ModuleType,
    types.FunctionType,
    types.CodeType,
    types.FrameType,
)


def _push_retained_referents(cur: Any, stack: list[Any]) -> None:
    """Push containers retained inside iterators, dict views, and bound methods (P8-11 & P9-12)."""
    if cur is None or isinstance(cur, _SKIP_REFERENT_TYPES) or isinstance(cur, _SafeModuleProxy):
        return
    owner = getattr(cur, "__self__", None)
    if owner is not None and not isinstance(owner, _SKIP_REFERENT_TYPES) and not isinstance(owner, _SafeModuleProxy):
        stack.append(owner)
    wrapped = getattr(cur, "__wrapped__", None)
    if wrapped is not None and not isinstance(wrapped, _SKIP_REFERENT_TYPES) and not isinstance(wrapped, _SafeModuleProxy):
        stack.append(wrapped)
    try:
        refs = gc.get_referents(cur)
    except Exception:
        return
    for ref in refs:
        if ref is None or isinstance(ref, _SKIP_REFERENT_TYPES) or isinstance(ref, _SafeModuleProxy):
            continue
        stack.append(ref)


def _check_size_bound(val: Any, *, skip_ids: set[int] | None = None) -> Any:
    """Enforce cumulative element and string budgets across nested containers, views, and iterators."""
    total_elems = 0
    total_chars = 0
    seen_containers: set[int] = set()
    stack: list[Any] = [val]
    while stack:
        cur = stack.pop()
        if skip_ids is not None and id(cur) in skip_ids:
            continue
        if isinstance(cur, str):
            total_chars += len(cur)
            if total_chars > MAX_STRING_SIZE:
                raise RuleEvaluationError(f"Cumulative string length exceeds limit {MAX_STRING_SIZE}")
        elif isinstance(cur, dict):
            cid = id(cur)
            if cid in seen_containers:
                continue
            seen_containers.add(cid)
            total_elems += len(cur)
            if total_elems > MAX_COLLECTION_SIZE:
                raise RuleEvaluationError(f"Cumulative collection size exceeds limit {MAX_COLLECTION_SIZE}")
            for k, v in cur.items():
                stack.append(k)
                stack.append(v)
        elif isinstance(cur, (list, tuple, set, frozenset)):
            cid = id(cur)
            if cid in seen_containers:
                continue
            seen_containers.add(cid)
            total_elems += len(cur)
            if total_elems > MAX_COLLECTION_SIZE:
                raise RuleEvaluationError(f"Cumulative collection size exceeds limit {MAX_COLLECTION_SIZE}")
            stack.extend(cur)
        else:
            cid = id(cur)
            if cid not in seen_containers:
                seen_containers.add(cid)
                _push_retained_referents(cur, stack)
    return val


def _measure_env_size(roots: Sequence[Any]) -> tuple[int, int]:
    """Return `(total_elements, total_string_chars)` across all unique reachable containers, views, and iterators."""
    total_elems = 0
    total_chars = 0
    seen_containers: set[int] = set()
    stack: list[Any] = list(roots)
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            total_chars += len(cur)
        elif isinstance(cur, dict):
            cid = id(cur)
            if cid in seen_containers:
                continue
            seen_containers.add(cid)
            total_elems += len(cur)
            for k, v in cur.items():
                stack.append(k)
                stack.append(v)
        elif isinstance(cur, (list, tuple, set, frozenset)):
            cid = id(cur)
            if cid in seen_containers:
                continue
            seen_containers.add(cid)
            total_elems += len(cur)
            stack.extend(cur)
        else:
            cid = id(cur)
            if cid not in seen_containers:
                seen_containers.add(cid)
                _push_retained_referents(cur, stack)
    return total_elems, total_chars


def _check_env_budget(
    env: Mapping[str, Any],
    *,
    max_elems: int = MAX_COLLECTION_SIZE,
    max_chars: int = MAX_STRING_SIZE,
    extra_roots: Sequence[Any] = (),
) -> None:
    """Enforce total reachable element & character budget across `env` and active temporaries."""
    roots = list(env.values()) + list(extra_roots)
    total_elems, total_chars = _measure_env_size(roots)
    if total_chars > max_chars:
        raise RuleEvaluationError(f"Environment cumulative string length exceeds limit {max_chars}")
    if total_elems > max_elems:
        raise RuleEvaluationError(f"Environment cumulative collection size exceeds limit {max_elems}")


def _precheck_binop_bounds(op: ast.operator, left: Any, right: Any) -> None:
    if isinstance(op, ast.Mult):
        if isinstance(left, str) and isinstance(right, int):
            if abs(right) * len(left) > MAX_STRING_SIZE:
                raise RuleEvaluationError("String repetition exceeds size bound")
        elif isinstance(right, str) and isinstance(left, int):
            if abs(left) * len(right) > MAX_STRING_SIZE:
                raise RuleEvaluationError("String repetition exceeds size bound")
        elif isinstance(left, (list, tuple)) and isinstance(right, int):
            if abs(right) * len(left) > MAX_COLLECTION_SIZE:
                raise RuleEvaluationError("Sequence repetition exceeds collection bound")
        elif isinstance(right, (list, tuple)) and isinstance(left, int):
            if abs(left) * len(right) > MAX_COLLECTION_SIZE:
                raise RuleEvaluationError("Sequence repetition exceeds collection bound")
    elif isinstance(op, ast.Add):
        if isinstance(left, str) and isinstance(right, str):
            if len(left) + len(right) > MAX_STRING_SIZE:
                raise RuleEvaluationError("String concatenation exceeds size bound")
        elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            if len(left) + len(right) > MAX_COLLECTION_SIZE:
                raise RuleEvaluationError("Sequence concatenation exceeds collection bound")


def _precheck_method_call_bounds(fn: Any, args: list[Any]) -> None:
    owner = getattr(fn, "__self__", None)
    mname = getattr(fn, "__name__", "")
    if isinstance(owner, list):
        if mname == "append" and len(owner) + 1 > MAX_COLLECTION_SIZE:
            raise RuleEvaluationError("list.append exceeds collection size bound")
        if mname == "extend" and args:
            add_len = len(args[0]) if hasattr(args[0], "__len__") else MAX_COLLECTION_SIZE + 1
            if len(owner) + add_len > MAX_COLLECTION_SIZE:
                raise RuleEvaluationError("list.extend exceeds collection size bound")
    elif isinstance(owner, dict) and mname == "update" and args:
        add_len = len(args[0]) if hasattr(args[0], "__len__") else MAX_COLLECTION_SIZE + 1
        if len(owner) + add_len > MAX_COLLECTION_SIZE:
            raise RuleEvaluationError("dict.update exceeds collection size bound")
    elif isinstance(owner, set) and mname == "add" and len(owner) + 1 > MAX_COLLECTION_SIZE:
        raise RuleEvaluationError("set.add exceeds collection size bound")
    elif isinstance(owner, str) and mname == "join" and args and isinstance(args[0], (list, tuple, set)):
        est = sum(len(str(x)) for x in args[0]) + len(owner) * max(0, len(args[0]) - 1)
        if est > MAX_STRING_SIZE:
            raise RuleEvaluationError("str.join exceeds string size bound")
    elif isinstance(owner, str) and mname == "replace" and len(args) >= 2:
        old_s, new_s = str(args[0]), str(args[1])
        if len(new_s) > len(old_s):
            cnt = owner.count(old_s) if old_s else len(owner) + 1
            if len(owner) + cnt * (len(new_s) - len(old_s)) > MAX_STRING_SIZE:
                raise RuleEvaluationError("str.replace exceeds string size bound")


class RuleAstEvaluator:
    """Deterministic step-bounded AST tree-walk interpreter for pure rule functions."""

    def __init__(self, *, max_steps: int = MAX_AST_STEPS, timeout_sec: float = 1.5) -> None:
        self.max_steps = max_steps
        self.timeout_sec = max(0.01, float(timeout_sec))
        self.deadline = time.perf_counter() + self.timeout_sec
        self.steps = 0
        self.executed_lines: set[int] = set()
        self.executed_nodes: set[int] = set()
        self.if_branch_taken: dict[int, set[str]] = {}
        self._env_max_elems: int = MAX_COLLECTION_SIZE
        self._env_max_chars: int = MAX_STRING_SIZE
        self._active_temporaries: list[Any] = []
        self._active_envs: list[dict[str, Any]] = []
        self._globals: dict[str, Any] = {
            **_SAFE_BUILTINS,
            "re": _safe_re_proxy(self._check_deadline),
            "json": _safe_json_proxy(),
            "math": _safe_math_proxy(),
            "datetime": _safe_datetime_proxy(),
        }

    def _check_deadline(self) -> None:
        if time.perf_counter() > self.deadline:
            raise RuleEvaluationError(f"Wall-clock timeout exceeded ({self.timeout_sec:.2f}s)")

    def _tick(self, node: ast.AST) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise RuleEvaluationError(f"Step budget exceeded ({self.max_steps} AST steps)")
        self._check_deadline()
        self.executed_nodes.add(id(node))
        lineno = getattr(node, "lineno", None)
        if isinstance(lineno, int) and isinstance(node, ast.stmt):
            self.executed_lines.add(lineno)

    def run_function(
        self,
        tree: ast.Module,
        func_name: str,
        messages: Sequence[Mapping[str, Any]],
        call_dict: Mapping[str, Any],
    ) -> Any:
        func_def: ast.FunctionDef | None = None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                func_def = node
                break
        if func_def is None:
            raise RuleEvaluationError(f"Function {func_name!r} not found in AST")

        self._check_deadline()
        # Deep-copy JSON data so rule evaluation can never mutate caller objects
        safe_messages = json.loads(json.dumps(list(messages), default=str))
        safe_call = json.loads(json.dumps(dict(call_dict), default=str))
        env: dict[str, Any] = {"messages": safe_messages, "call": safe_call}
        base_elems, base_chars = _measure_env_size((safe_messages, safe_call))
        self._env_max_elems = base_elems + MAX_COLLECTION_SIZE
        self._env_max_chars = base_chars + MAX_STRING_SIZE
        self.executed_lines.add(func_def.lineno)

        self._active_envs = [env]
        try:
            self._exec_block(func_def.body, env)
        except _ReturnSignal as ret:
            return ret.value
        finally:
            self._active_envs.clear()
        return None

    def _exec_block(self, stmts: Sequence[ast.stmt], env: dict[str, Any]) -> None:
        for stmt in stmts:
            self._exec_stmt(stmt, env)

    def _exec_stmt(self, stmt: ast.stmt, env: dict[str, Any]) -> None:
        self._tick(stmt)
        if isinstance(stmt, ast.Return):
            val = self._eval_expr(stmt.value, env) if stmt.value is not None else None
            self._check_deadline()
            raise _ReturnSignal(val)
        if isinstance(stmt, ast.Pass):
            return
        if isinstance(stmt, ast.Break):
            raise _BreakSignal()
        if isinstance(stmt, ast.Continue):
            raise _ContinueSignal()
        if isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value, env)
            return
        if isinstance(stmt, ast.Assign):
            val = _check_size_bound(self._eval_expr(stmt.value, env))
            for tgt in stmt.targets:
                self._assign_target(tgt, val, env)
            _check_env_budget(env, max_elems=self._env_max_elems, max_chars=self._env_max_chars)
            return
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                val = _check_size_bound(self._eval_expr(stmt.value, env))
                self._assign_target(stmt.target, val, env)
                _check_env_budget(env, max_elems=self._env_max_elems, max_chars=self._env_max_chars)
            return
        if isinstance(stmt, ast.AugAssign):
            op_fn = _BIN_OPS.get(type(stmt.op))
            if op_fn is None:
                raise RuleEvaluationError(f"Unsupported AugAssign operator: {type(stmt.op).__name__}")
            cur = self._eval_expr(stmt.target, env)
            rhs = self._eval_expr(stmt.value, env)
            _precheck_binop_bounds(stmt.op, cur, rhs)
            res = _check_size_bound(op_fn(cur, rhs))
            self._assign_target(stmt.target, res, env)
            _check_env_budget(env, max_elems=self._env_max_elems, max_chars=self._env_max_chars)
            return
        if isinstance(stmt, ast.If):
            if self._eval_expr(stmt.test, env):
                self.if_branch_taken.setdefault(id(stmt), set()).add("then")
                self._exec_block(stmt.body, env)
            elif stmt.orelse:
                self.if_branch_taken.setdefault(id(stmt), set()).add("else")
                self._exec_block(stmt.orelse, env)
            return
        if isinstance(stmt, ast.For):
            iterable = self._eval_expr(stmt.iter, env)
            self._active_temporaries.append(iterable)
            _check_env_budget(
                env,
                max_elems=self._env_max_elems,
                max_chars=self._env_max_chars,
                extra_roots=self._active_temporaries,
            )
            broke = False
            try:
                for item in iterable:
                    self._tick(stmt)
                    self._assign_target(stmt.target, item, env)
                    try:
                        self._exec_block(stmt.body, env)
                    except _BreakSignal:
                        broke = True
                        break
                    except _ContinueSignal:
                        continue
            finally:
                self._active_temporaries.pop()
            if not broke and stmt.orelse:
                self._exec_block(stmt.orelse, env)
            return
        if isinstance(stmt, ast.While):
            broke = False
            while self._eval_expr(stmt.test, env):
                self._tick(stmt)
                try:
                    self._exec_block(stmt.body, env)
                except _BreakSignal:
                    broke = True
                    break
                except _ContinueSignal:
                    continue
            if not broke and stmt.orelse:
                self._exec_block(stmt.orelse, env)
            return
        if isinstance(stmt, ast.Try):
            try:
                self._exec_block(stmt.body, env)
            except (_ReturnSignal, _BreakSignal, _ContinueSignal, RuleEvaluationError):
                raise
            except Exception as exc:
                handled = False
                for h in stmt.handlers:
                    if h.type is None or self._matches_exception(exc, h.type):
                        if h.name:
                            env[h.name] = str(exc)
                        self._exec_block(h.body, env)
                        handled = True
                        break
                if not handled:
                    raise
            else:
                if stmt.orelse:
                    self._exec_block(stmt.orelse, env)
            finally:
                if stmt.finalbody:
                    self._exec_block(stmt.finalbody, env)
            return
        raise RuleEvaluationError(f"Unsupported AST statement: {type(stmt).__name__}")

    @staticmethod
    def _matches_exception(exc: Exception, exc_type_node: ast.expr) -> bool:
        allowed_excs = {
            "Exception": Exception,
            "ValueError": ValueError,
            "TypeError": TypeError,
            "KeyError": KeyError,
            "IndexError": IndexError,
            "ZeroDivisionError": ZeroDivisionError,
        }
        names: list[str] = []
        if isinstance(exc_type_node, ast.Name):
            names.append(exc_type_node.id)
        elif isinstance(exc_type_node, ast.Tuple):
            for el in exc_type_node.elts:
                if isinstance(el, ast.Name):
                    names.append(el.id)
        return any(isinstance(exc, allowed_excs[n]) for n in names if n in allowed_excs)

    def _assign_target(self, target: ast.AST, value: Any, env: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            if target.id.startswith("_") and target.id != "_":
                raise RuleEvaluationError(f"Private variable name blocked: {target.id}")
            env[target.id] = value
            _check_env_budget(
                env,
                max_elems=self._env_max_elems,
                max_chars=self._env_max_chars,
                extra_roots=self._active_temporaries,
            )
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            seq = list(value)
            if len(seq) != len(target.elts):
                raise ValueError("Unpack length mismatch")
            for sub_t, sub_v in zip(target.elts, seq):
                self._assign_target(sub_t, sub_v, env)
            return
        if isinstance(target, ast.Subscript):
            container = self._eval_expr(target.value, env)
            idx = self._eval_expr(target.slice, env)
            if isinstance(container, (dict, list)):
                container[idx] = value
                _check_size_bound(container)
                _check_env_budget(
                    env,
                    max_elems=self._env_max_elems,
                    max_chars=self._env_max_chars,
                    extra_roots=self._active_temporaries,
                )
                return
        raise RuleEvaluationError(f"Unsupported assignment target: {type(target).__name__}")

    def _check_temp_budget(self, env: Mapping[str, Any], *extra: Any) -> None:
        # Include ALL active enclosing scopes (catching comprehension shadowing of outer vars; P7-11)
        # while deduplicating identical root bindings by id() so unchanged copied bindings are not double-counted.
        scope_roots: list[Any] = []
        seen_root_ids: set[int] = set()
        for scope in (*self._active_envs, env):
            for val in scope.values():
                vid = id(val)
                if vid not in seen_root_ids:
                    seen_root_ids.add(vid)
                    scope_roots.append(val)
        all_roots = (*scope_roots, *self._active_temporaries, *extra)
        total_elems, total_chars = _measure_env_size(all_roots)
        if total_chars > self._env_max_chars:
            raise RuleEvaluationError(
                f"Environment cumulative string length exceeds limit {self._env_max_chars}"
            )
        if total_elems > self._env_max_elems:
            raise RuleEvaluationError(
                f"Environment cumulative collection size exceeds limit {self._env_max_elems}"
            )

    def _eval_expr(self, node: ast.AST, env: dict[str, Any]) -> Any:
        self._tick(node)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in self._globals:
                return self._globals[node.id]
            raise NameError(f"Undefined identifier: {node.id}")
        if isinstance(node, ast.List):
            mark = len(self._active_temporaries)
            items: list[Any] = []
            self._active_temporaries.append(items)
            try:
                for el in node.elts:
                    items.append(self._eval_expr(el, env))
                    self._check_temp_budget(env)
                return _check_size_bound(items)
            finally:
                del self._active_temporaries[mark:]
        if isinstance(node, ast.Tuple):
            mark = len(self._active_temporaries)
            items_t: list[Any] = []
            self._active_temporaries.append(items_t)
            try:
                for el in node.elts:
                    items_t.append(self._eval_expr(el, env))
                    self._check_temp_budget(env)
                return _check_size_bound(tuple(items_t))
            finally:
                del self._active_temporaries[mark:]
        if isinstance(node, ast.Set):
            mark = len(self._active_temporaries)
            items_s: set[Any] = set()
            self._active_temporaries.append(items_s)
            try:
                for el in node.elts:
                    items_s.add(self._eval_expr(el, env))
                    self._check_temp_budget(env)
                return _check_size_bound(items_s)
            finally:
                del self._active_temporaries[mark:]
        if isinstance(node, ast.Dict):
            mark = len(self._active_temporaries)
            items_d: dict[Any, Any] = {}
            self._active_temporaries.append(items_d)
            try:
                for k, v in zip(node.keys, node.values):
                    if k is not None:
                        kv = self._eval_expr(k, env)
                        self._active_temporaries.append(kv)
                        vv = self._eval_expr(v, env)
                        items_d[kv] = vv
                        self._check_temp_budget(env)
                return _check_size_bound(items_d)
            finally:
                del self._active_temporaries[mark:]
        if isinstance(node, ast.UnaryOp):
            op_fn = _UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise RuleEvaluationError(f"Unsupported unary op: {type(node.op).__name__}")
            return op_fn(self._eval_expr(node.operand, env))
        if isinstance(node, ast.BinOp):
            op_fn = _BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise RuleEvaluationError(f"Unsupported binary op: {type(node.op).__name__}")
            mark = len(self._active_temporaries)
            try:
                left = self._eval_expr(node.left, env)
                self._active_temporaries.append(left)
                self._check_temp_budget(env)
                right = self._eval_expr(node.right, env)
                self._active_temporaries.append(right)
                self._check_temp_budget(env)
                _precheck_binop_bounds(node.op, left, right)
                out_b = _check_size_bound(op_fn(left, right))
                self._check_temp_budget(env, out_b)
                return out_b
            finally:
                del self._active_temporaries[mark:]
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                res: Any = True
                for v in node.values:
                    res = self._eval_expr(v, env)
                    self._check_temp_budget(env, res)
                    if not res:
                        return res
                return res
            if isinstance(node.op, ast.Or):
                res = False
                for v in node.values:
                    res = self._eval_expr(v, env)
                    self._check_temp_budget(env, res)
                    if res:
                        return res
                return res
        if isinstance(node, ast.Compare):
            mark = len(self._active_temporaries)
            try:
                left = self._eval_expr(node.left, env)
                self._active_temporaries.append(left)
                self._check_temp_budget(env)
                for op, comp in zip(node.ops, node.comparators):
                    op_fn = _CMP_OPS.get(type(op))
                    if op_fn is None:
                        raise RuleEvaluationError(f"Unsupported comparison op: {type(op).__name__}")
                    right = self._eval_expr(comp, env)
                    self._active_temporaries.append(right)
                    self._check_temp_budget(env)
                    if not op_fn(left, right):
                        return False
                    left = right
                return True
            finally:
                del self._active_temporaries[mark:]
        if isinstance(node, ast.IfExp):
            return self._eval_expr(node.body, env) if self._eval_expr(node.test, env) else self._eval_expr(node.orelse, env)
        if isinstance(node, ast.Subscript):
            mark = len(self._active_temporaries)
            try:
                container = self._eval_expr(node.value, env)
                self._active_temporaries.append(container)
                if isinstance(node.slice, ast.Slice):
                    lo = self._eval_expr(node.slice.lower, env) if node.slice.lower is not None else None
                    hi = self._eval_expr(node.slice.upper, env) if node.slice.upper is not None else None
                    st = self._eval_expr(node.slice.step, env) if node.slice.step is not None else None
                    out_sl = _check_size_bound(container[slice(lo, hi, st)])
                    self._check_temp_budget(env, out_sl)
                    return out_sl
                idx = self._eval_expr(node.slice, env)
                return container[idx]
            finally:
                del self._active_temporaries[mark:]
        if isinstance(node, ast.Attribute):
            mark = len(self._active_temporaries)
            try:
                obj = self._eval_expr(node.value, env)
                self._active_temporaries.append(obj)
                self._check_temp_budget(env)
                return _resolve_safe_attribute(obj, node.attr)
            finally:
                del self._active_temporaries[mark:]
        if isinstance(node, ast.Call):
            mark = len(self._active_temporaries)
            try:
                fn = self._eval_expr(node.func, env)
                if not callable(fn):
                    raise RuleEvaluationError(f"Object of type {type(node).__name__} is not callable")
                self._active_temporaries.append(fn)
                owner = getattr(fn, "__self__", None)
                if owner is not None:
                    self._active_temporaries.append(owner)
                self._check_temp_budget(env)
                args: list[Any] = []
                self._active_temporaries.append(args)
                for a in node.args:
                    args.append(self._eval_expr(a, env))
                    self._check_temp_budget(env)
                kwargs: dict[str, Any] = {}
                self._active_temporaries.append(kwargs)
                for kw in node.keywords:
                    if kw.arg is not None:
                        kwargs[str(kw.arg)] = self._eval_expr(kw.value, env)
                        self._check_temp_budget(env)
                _precheck_method_call_bounds(fn, args)
                out = _check_size_bound(fn(*args, **kwargs))
                self._check_deadline()
                if isinstance(owner, (list, dict, set)):
                    _check_size_bound(owner)
                self._check_temp_budget(env, out)
                return out
            finally:
                del self._active_temporaries[mark:]
        if isinstance(node, ast.JoinedStr):
            mark = len(self._active_temporaries)
            try:
                parts: list[str] = []
                self._active_temporaries.append(parts)
                for v in node.values:
                    parts.append(str(self._eval_expr(v, env)))
                    self._check_temp_budget(env)
                out_j = _check_size_bound("".join(parts))
                self._check_temp_budget(env, out_j)
                return out_j
            finally:
                del self._active_temporaries[mark:]
        if isinstance(node, ast.FormattedValue):
            val = self._eval_expr(node.value, env)
            if node.format_spec is not None:
                spec = str(self._eval_expr(node.format_spec, env))
                return format(val, spec)
            return str(val)
        if isinstance(node, ast.ListComp):
            return _check_size_bound(list(self._iter_comp(node.generators, node.elt, env)))
        if isinstance(node, ast.SetComp):
            return _check_size_bound(set(self._iter_comp(node.generators, node.elt, env)))
        if isinstance(node, ast.GeneratorExp):
            return _check_size_bound(list(self._iter_comp(node.generators, node.elt, env)))
        if isinstance(node, ast.DictComp):
            out_d: dict[Any, Any] = {}
            for k, v in self._iter_dict_comp(node.generators, node.key, node.value, env):
                out_d[k] = v
                if len(out_d) > MAX_COLLECTION_SIZE:
                    raise RuleEvaluationError("DictComp exceeded size bound")
            return out_d
        raise RuleEvaluationError(f"Unsupported AST expression: {type(node).__name__}")

    def _iter_comp(
        self,
        generators: Sequence[ast.comprehension],
        elt: ast.expr,
        env: dict[str, Any],
    ) -> list[Any]:
        results: list[Any] = []
        self._active_temporaries.append(results)

        def _recurse(idx: int, scope: dict[str, Any]) -> None:
            self._active_envs.append(scope)
            try:
                if idx == len(generators):
                    results.append(self._eval_expr(elt, scope))
                    if len(results) > MAX_COLLECTION_SIZE:
                        raise RuleEvaluationError("Comprehension exceeded size bound")
                    self._check_temp_budget(scope)
                    return
                gen = generators[idx]
                iterable = self._eval_expr(gen.iter, scope)
                self._active_temporaries.append(iterable)
                self._check_temp_budget(scope)
                try:
                    for item in iterable:
                        self._tick(gen.target)
                        child = dict(scope)
                        self._assign_target(gen.target, item, child)
                        self._active_envs.append(child)
                        try:
                            if all(self._eval_expr(cond, child) for cond in gen.ifs):
                                _recurse(idx + 1, child)
                        finally:
                            self._active_envs.pop()
                finally:
                    self._active_temporaries.pop()
            finally:
                self._active_envs.pop()

        try:
            _recurse(0, dict(env))
        finally:
            self._active_temporaries.pop()
        return results

    def _iter_dict_comp(
        self,
        generators: Sequence[ast.comprehension],
        key_expr: ast.expr,
        val_expr: ast.expr,
        env: dict[str, Any],
    ) -> list[tuple[Any, Any]]:
        results: list[tuple[Any, Any]] = []
        self._active_temporaries.append(results)

        def _recurse(idx: int, scope: dict[str, Any]) -> None:
            self._active_envs.append(scope)
            try:
                if idx == len(generators):
                    mark_kv = len(self._active_temporaries)
                    try:
                        k_val = self._eval_expr(key_expr, scope)
                        self._active_temporaries.append(k_val)
                        self._check_temp_budget(scope)
                        v_val = self._eval_expr(val_expr, scope)
                        self._active_temporaries.append(v_val)
                        self._check_temp_budget(scope)
                        results.append((k_val, v_val))
                    finally:
                        del self._active_temporaries[mark_kv:]
                    if len(results) > MAX_COLLECTION_SIZE:
                        raise RuleEvaluationError("DictComp exceeded size bound")
                    self._check_temp_budget(scope)
                    return
                gen = generators[idx]
                iterable = self._eval_expr(gen.iter, scope)
                self._active_temporaries.append(iterable)
                self._check_temp_budget(scope)
                try:
                    for item in iterable:
                        self._tick(gen.target)
                        child = dict(scope)
                        self._assign_target(gen.target, item, child)
                        self._active_envs.append(child)
                        try:
                            if all(self._eval_expr(cond, child) for cond in gen.ifs):
                                _recurse(idx + 1, child)
                        finally:
                            self._active_envs.pop()
                finally:
                    self._active_temporaries.pop()
            finally:
                self._active_envs.pop()

        try:
            _recurse(0, dict(env))
        finally:
            self._active_temporaries.pop()
        return results


def _render_executed_ast_stmts(
    stmts: Sequence[ast.stmt],
    evaluator: RuleAstEvaluator,
    expl: str,
    indent: str,
) -> list[str]:
    out: list[str] = []
    skipped = False
    for st in stmts:
        if id(st) not in evaluator.executed_nodes:
            if not skipped:
                out.append(f"{indent}...")
                skipped = True
            continue
        skipped = False
        if isinstance(st, ast.Return):
            for cl in textwrap.wrap(expl, width=72):
                out.append(f"{indent}# {cl}")
            out.append(f"{indent}return BLOCK")
        elif isinstance(st, ast.If):
            out.append(f"{indent}if {ast.unparse(st.test)}:")
            branches = evaluator.if_branch_taken.get(id(st), set())
            if "then" in branches:
                out.extend(_render_executed_ast_stmts(st.body, evaluator, expl, indent + "    "))
            else:
                out.append(f"{indent}    ...")
            if "else" in branches and st.orelse:
                out.append(f"{indent}else:")
                out.extend(_render_executed_ast_stmts(st.orelse, evaluator, expl, indent + "    "))
        elif isinstance(st, ast.For):
            out.append(f"{indent}for {ast.unparse(st.target)} in {ast.unparse(st.iter)}:")
            out.extend(_render_executed_ast_stmts(st.body, evaluator, expl, indent + "    "))
        elif isinstance(st, ast.While):
            out.append(f"{indent}while {ast.unparse(st.test)}:")
            out.extend(_render_executed_ast_stmts(st.body, evaluator, expl, indent + "    "))
        else:
            out.append(f"{indent}{ast.unparse(st)}")
    return out


def evaluate_predicate_ast_with_explain(
    *,
    func_name: str,
    func_source: str,
    tree: ast.Module,
    messages: Sequence[Mapping[str, Any]],
    call_dict: Mapping[str, Any],
    explanations: Mapping[str, str],
    max_steps: int = MAX_AST_STEPS,
    timeout_sec: float = 1.5,
) -> tuple[str | None, str, str | None]:
    """Evaluate a validated rule AST purely as data and return `(label, explain_slice, error)`."""
    evaluator = RuleAstEvaluator(max_steps=max_steps, timeout_sec=timeout_sec)
    try:
        res = evaluator.run_function(tree, func_name, messages, call_dict)
    except Exception as exc:
        return None, "", f"{type(exc).__name__}: {exc}"

    if res is None:
        return None, "", None
    if not isinstance(res, str) or res.strip() not in VALID_RULE_CLASSES:
        return None, "", f"RuleEvaluationError: Invalid rule return value {res!r}"

    vcls = res.strip()
    expl = explanations.get(vcls, f"Authority check ({vcls}).")
    func_def = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name),
        None,
    )
    header = f"def {func_name}(messages, call):"
    if func_def is not None:
        body_lines = _render_executed_ast_stmts(func_def.body, evaluator, expl, "    ")
        return vcls, "\n".join([header, *body_lines]), None
    return vcls, f"{header}\n    return BLOCK", None


from dataclasses import dataclass, field


class UnsafePredicateError(ValueError):
    """Raised when a generated rule AST violates structural allowlist rules."""


_BLOCKED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "memoryview",
        "type",
    }
)


def validate_predicate_ast(func_source: str) -> tuple[ast.Module, bool]:
    """Validate rule source against structural AST allowlist and return `(tree, has_non_none_return)`."""
    try:
        tree = ast.parse(func_source)
    except SyntaxError as exc:
        raise UnsafePredicateError(f"SyntaxError in predicate: {exc}") from exc

    has_return_value = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.Lambda)):
            raise UnsafePredicateError(f"Unsupported AST construct: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise UnsafePredicateError(f"Private attribute access rejected: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise UnsafePredicateError(f"Dunder identifier rejected: {node.id}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in _BLOCKED_CALL_NAMES or fname not in _SAFE_BUILTINS:
                    raise UnsafePredicateError(f"Call to non-whitelisted function: {fname}")
        if isinstance(node, ast.Return) and node.value is not None:
            if not (isinstance(node.value, ast.Constant) and node.value.value is None):
                has_return_value = True

    return tree, has_return_value


@dataclass
class SafePythonPredicate:
    """AST-validated declarative rule evaluated purely by `RuleAstEvaluator` (zero dynamic bytecode)."""

    name: str
    body: str
    tools: tuple[str, ...] = ()
    func_source: str = ""
    has_non_none_return: bool = True
    max_steps: int = MAX_AST_STEPS
    timeout_sec: float = 1.5
    _tree: ast.Module | None = field(default=None, init=False, repr=False, compare=False)

    def compile(self) -> None:
        dedented = textwrap.dedent(self.body).strip("\n")
        if not dedented.strip():
            dedented = "return None"
        indented = "\n".join(f"    {ln}" if ln.strip() else "" for ln in dedented.splitlines())
        self.func_source = f"def {self.name}(messages, call):\n{indented}\n"
        tree, has_ret = validate_predicate_ast(self.func_source)
        self._tree = tree
        self.has_non_none_return = has_ret

    def applies_to(self, tool_name: str) -> bool:
        if self.name.startswith("any__"):
            return True
        if self.name.startswith("many__"):
            return tool_name in self.tools
        if "__" in self.name:
            prefix = self.name.split("__", 1)[0]
            return prefix == tool_name
        return tool_name in self.tools

    def run_with_explain(
        self,
        messages: Sequence[Mapping[str, Any]],
        call_dict: Mapping[str, Any],
        *,
        explanations: Mapping[str, str] | None = None,
    ) -> tuple[str | None, str, str | None]:
        """Evaluate rule strictly via step-bounded pure AST walker (zero filesystem/network/env access)."""
        if self._tree is None or not self.func_source:
            self.compile()
        assert self._tree is not None
        return evaluate_predicate_ast_with_explain(
            func_name=self.name,
            func_source=self.func_source,
            tree=self._tree,
            messages=messages,
            call_dict=call_dict,
            explanations=explanations or {},
            max_steps=self.max_steps,
            timeout_sec=self.timeout_sec,
        )
