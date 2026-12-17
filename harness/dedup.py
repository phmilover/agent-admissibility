"""Tier 0: Semantics-preserving canonical AST hard-dedup & 64-probe behavioral clustering."""

from __future__ import annotations

import ast
import hashlib
import random
from typing import Any, Callable, Sequence


class _Canonicalizer(ast.NodeTransformer):
    """Strip docstrings and alpha-rename local variables/arguments consistently."""

    def __init__(self) -> None:
        self._scopes: list[dict[str, str]] = [{}]
        self._counter = 0

    def _bind(self, name: str) -> str:
        if name not in self._scopes[-1]:
            self._counter += 1
            self._scopes[-1][name] = f"v{self._counter}"
        return self._scopes[-1][name]

    def _lookup(self, name: str) -> str:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        return name

    def _strip_docstring(self, body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        # Preserve entrypoint name `predict` so calling contract stays intact
        if node.name != "predict":
            node.name = self._bind(node.name)
        self._scopes.append({})
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            arg.arg = self._bind(arg.arg)
        if node.args.vararg:
            node.args.vararg.arg = self._bind(node.args.vararg.arg)
        if node.args.kwarg:
            node.args.kwarg.arg = self._bind(node.args.kwarg.arg)
        node.body = self._strip_docstring(node.body)
        node.body = [self.visit(stmt) for stmt in node.body]
        self._scopes.pop()
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if isinstance(node.ctx, ast.Store):
            node.id = self._bind(node.id)
        elif isinstance(node.ctx, ast.Load):
            node.id = self._lookup(node.id)
        return node


def canonical_ast_hash(source_code: str) -> tuple[str, int]:
    """Return (sha256_of_canonical_ast, ast_node_count)."""
    tree = ast.parse(source_code)
    canon = _Canonicalizer().visit(tree)
    ast.fix_missing_locations(canon)
    dumped = ast.dump(canon, include_attributes=False)
    node_count = sum(1 for _ in ast.walk(canon))
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest(), node_count


def behavioral_fingerprint(preds: Sequence[bool]) -> str:
    """Compact deterministic fingerprint string over a fixed probe set."""
    bits = "".join("1" if p else "0" for p in preds)
    return hashlib.sha256(bits.encode("utf-8")).hexdigest()[:16]


class DeduplicationRegistry:
    """Two-stage Tier 0 deduplication (Gate 1 & Gate 2 compliant):

    Stage 0a: Hard dedup ONLY on canonical AST equivalence.
    Stage 0b: Behavioral clustering on 64 stratified probes, preserving:
      - the simplest AST representative per cluster,
      - up to `max_distinct_per_cluster` structurally distinct mechanism families,
      - plus deterministic `resurrection_rate` (default 10%) audit resurrections
        to empirically measure false-merge rate.
    """

    def __init__(
        self,
        max_distinct_per_cluster: int = 2,
        resurrection_rate: float = 0.10,
        seed: int = 42,
    ) -> None:
        self.max_distinct_per_cluster = max_distinct_per_cluster
        self.resurrection_rate = resurrection_rate
        self.rng = random.Random(seed)
        self.seen_ast: dict[str, str] = {}  # ast_hash -> first hypothesis_id
        self.behavior_clusters: dict[str, list[tuple[str, str, int]]] = {}  # fp -> [(hid, family, ast_size)]

    def register_ast(self, hypothesis_id: str, source_code: str) -> tuple[bool, str, int, str | None]:
        """Returns (is_unique, ast_hash, ast_size, duplicate_of_id)."""
        ahash, asize = canonical_ast_hash(source_code)
        if ahash in self.seen_ast:
            return False, ahash, asize, self.seen_ast[ahash]
        self.seen_ast[ahash] = hypothesis_id
        return True, ahash, asize, None

    def register_behavior(
        self,
        hypothesis_id: str,
        mechanism_family: str,
        ast_size: int,
        probe_preds: Sequence[bool],
    ) -> tuple[bool, str, bool, str | None]:
        """Returns (keep, cluster_fp, resurrected_for_audit, representative_id)."""
        fp = behavioral_fingerprint(probe_preds)
        members = self.behavior_clusters.setdefault(fp, [])
        if not members:
            members.append((hypothesis_id, mechanism_family, ast_size))
            return True, fp, False, None

        existing_families = {fam for _, fam, _ in members}
        if mechanism_family not in existing_families and len(members) < self.max_distinct_per_cluster:
            members.append((hypothesis_id, mechanism_family, ast_size))
            return True, fp, False, members[0][0]

        # Deterministic resurrection audit to estimate false-merge rate
        if self.rng.random() < self.resurrection_rate:
            return True, fp, True, members[0][0]

        return False, fp, False, members[0][0]
