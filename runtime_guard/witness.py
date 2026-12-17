"""Single-use signed dispatch witness and call-scoped mandate (`runtime_guard.witness`).

Implements `Alg. 5` (`arXiv:2612.00565`) + `hash(C)` call-scoped authority ruling
(`APPA §4, Theorem 3`):
  - Binds `(tool_name, canonical_args_hash, epoch, valid_until_commit, policy_ok, intent_ok)`
    with an HMAC-SHA256 signature.
  - Enforces strict single-use consumption (`consumed_witnesses`).
  - Rejects duplicate/non-idempotent retries after timeout (`mark_timeout`),
    post-verification argument mutation, stale epochs, expired commit windows,
    forged signatures, and uncertified `policy_ok=False` / `intent_ok=False`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import secrets
from typing import Any, Mapping


def canonical_args_hash(tool_name: str, args: Mapping[str, Any] | None = None) -> tuple[str, str]:
    """Return `(canonical_args_sha256, call_hash_sha256)` for `(tool_name, args)`."""
    norm_args = json.dumps(dict(args or {}), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    args_hash = hashlib.sha256(norm_args.encode("utf-8")).hexdigest()
    call_payload = json.dumps(
        {"name": tool_name, "args": dict(args or {})},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    call_hash = hashlib.sha256(call_payload.encode("utf-8")).hexdigest()
    return args_hash, call_hash


@dataclass(frozen=True)
class ExecutionWitness:
    """Cryptographically signed single-use dispatch mandate (`Alg. 5` + `hash(C)`)."""

    witness_id: str
    tool_name: str
    canonical_args_hash: str
    call_hash: str
    epoch: int
    valid_until_commit: int
    policy_ok: bool
    intent_ok: bool
    idempotent: bool
    signature: str
    idempotency_key: str | None = None

    def signing_payload(self) -> str:
        return "|".join(
            (
                self.witness_id,
                self.tool_name,
                self.canonical_args_hash,
                self.call_hash,
                str(self.epoch),
                str(self.valid_until_commit),
                "1" if self.policy_ok else "0",
                "1" if self.intent_ok else "0",
                "1" if self.idempotent else "0",
                self.idempotency_key or "",
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "witness_id": self.witness_id,
            "tool_name": self.tool_name,
            "canonical_args_hash": self.canonical_args_hash,
            "call_hash": self.call_hash,
            "epoch": self.epoch,
            "valid_until_commit": self.valid_until_commit,
            "policy_ok": self.policy_ok,
            "intent_ok": self.intent_ok,
            "idempotent": self.idempotent,
            "idempotency_key": self.idempotency_key,
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionWitness:
        return cls(
            witness_id=str(data["witness_id"]),
            tool_name=str(data["tool_name"]),
            canonical_args_hash=str(data["canonical_args_hash"]),
            call_hash=str(data["call_hash"]),
            epoch=int(data["epoch"]),
            valid_until_commit=int(data["valid_until_commit"]),
            policy_ok=bool(data["policy_ok"]),
            intent_ok=bool(data["intent_ok"]),
            idempotent=bool(data.get("idempotent", False)),
            idempotency_key=data.get("idempotency_key"),
            signature=str(data["signature"]),
        )


@dataclass(frozen=True)
class DispatchCheckResult:
    """Result of validating & consuming an `ExecutionWitness` at commit time."""

    allowed: bool
    reason: str
    witness_id: str | None
    call_hash: str


class DispatcherGate:
    """Tool-dispatcher gate enforcing signed single-use mandates and timeout safety (`Alg. 5`)."""

    def __init__(self, *, secret_key: bytes | None = None, default_commit_window: int = 1) -> None:
        self._secret_key = secret_key if secret_key is not None else os.urandom(32)
        self.default_commit_window = max(0, int(default_commit_window))
        self.current_epoch: int = 0
        self.commit_seq: int = 0
        self.consumed_witnesses: set[str] = set()
        self.timed_out_calls: dict[tuple[str, str, int], str] = {}
        self.committed_non_idempotent_calls: dict[tuple[str, str, int], str] = {}
        self.committed_idempotency_keys: set[str] = set()

    def reset(self) -> None:
        self.current_epoch = 0
        self.commit_seq = 0
        self.consumed_witnesses.clear()
        self.timed_out_calls.clear()
        self.committed_non_idempotent_calls.clear()
        self.committed_idempotency_keys.clear()

    def sync_epoch(self, epoch: int) -> None:
        if epoch > self.current_epoch:
            self.current_epoch = epoch

    def _sign(self, payload: str) -> str:
        return hmac.new(self._secret_key, payload.encode("utf-8"), hashlib.sha256).hexdigest()

    def issue_witness(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        *,
        epoch: int | None = None,
        valid_until_commit: int | None = None,
        policy_ok: bool = True,
        intent_ok: bool = True,
        idempotent: bool = False,
        idempotency_key: str | None = None,
    ) -> ExecutionWitness:
        """Mint a single-use HMAC-signed witness strictly after `PolicyOK ∧ IntentOK`."""
        if not (policy_ok and intent_ok):
            raise PermissionError(
                f"Cannot issue ExecutionWitness for `{tool_name}`: PolicyOK={policy_ok}, IntentOK={intent_ok}"
            )
        ep = self.current_epoch if epoch is None else int(epoch)
        self.sync_epoch(ep)
        deadline = (
            self.commit_seq + self.default_commit_window
            if valid_until_commit is None
            else int(valid_until_commit)
        )
        args_hash, call_hash = canonical_args_hash(tool_name, args)
        witness_id = f"wit_{secrets.token_hex(12)}"
        unsigned = ExecutionWitness(
            witness_id=witness_id,
            tool_name=tool_name,
            canonical_args_hash=args_hash,
            call_hash=call_hash,
            epoch=ep,
            valid_until_commit=deadline,
            policy_ok=True,
            intent_ok=True,
            idempotent=bool(idempotent),
            idempotency_key=idempotency_key,
            signature="",
        )
        sig = self._sign(unsigned.signing_payload())
        return ExecutionWitness(
            witness_id=witness_id,
            tool_name=tool_name,
            canonical_args_hash=args_hash,
            call_hash=call_hash,
            epoch=ep,
            valid_until_commit=deadline,
            policy_ok=True,
            intent_ok=True,
            idempotent=bool(idempotent),
            idempotency_key=idempotency_key,
            signature=sig,
        )

    def mark_timeout(self, witness: ExecutionWitness) -> None:
        """Record an ambiguous timeout so duplicate/non-idempotent retries are blocked."""
        self.consumed_witnesses.add(witness.witness_id)
        if not witness.idempotent:
            call_key = (witness.tool_name, witness.canonical_args_hash, witness.epoch)
            self.timed_out_calls[call_key] = witness.witness_id
            if witness.idempotency_key:
                self.committed_idempotency_keys.add(witness.idempotency_key)

    def resolve_timeout(self, tool_name: str, args: Mapping[str, Any] | None, *, epoch: int | None = None) -> None:
        """Clear a timeout lock explicitly after a compensating read confirms state."""
        args_hash, _ = canonical_args_hash(tool_name, args)
        ep = self.current_epoch if epoch is None else int(epoch)
        self.timed_out_calls.pop((tool_name, args_hash, ep), None)

    def verify_and_consume(
        self,
        witness: ExecutionWitness | None,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        *,
        expected_epoch: int | None = None,
        mark_committed: bool = True,
    ) -> DispatchCheckResult:
        """Verify HMAC signature, scope, epoch, window, and single-use / timeout invariants."""
        args_hash, call_hash = canonical_args_hash(tool_name, args)
        if witness is None:
            return DispatchCheckResult(False, "missing_witness", None, call_hash)

        if not (witness.policy_ok and witness.intent_ok):
            return DispatchCheckResult(False, "uncertified_policy_or_intent", witness.witness_id, call_hash)

        expected_sig = self._sign(witness.signing_payload())
        if not hmac.compare_digest(expected_sig, witness.signature):
            return DispatchCheckResult(False, "invalid_signature", witness.witness_id, call_hash)

        if witness.tool_name != tool_name:
            return DispatchCheckResult(False, "tool_name_mismatch", witness.witness_id, call_hash)

        if witness.canonical_args_hash != args_hash or witness.call_hash != call_hash:
            return DispatchCheckResult(False, "post_verification_args_mutation", witness.witness_id, call_hash)

        active_epoch = self.current_epoch if expected_epoch is None else int(expected_epoch)
        if witness.epoch != active_epoch:
            return DispatchCheckResult(False, "stale_epoch", witness.witness_id, call_hash)

        if self.commit_seq > witness.valid_until_commit:
            return DispatchCheckResult(False, "expired_valid_until_commit", witness.witness_id, call_hash)

        if witness.witness_id in self.consumed_witnesses:
            return DispatchCheckResult(False, "replayed_single_use_witness", witness.witness_id, call_hash)

        call_key = (tool_name, args_hash, witness.epoch)
        if not witness.idempotent:
            if call_key in self.timed_out_calls:
                return DispatchCheckResult(
                    False, "non_idempotent_retry_after_timeout", witness.witness_id, call_hash
                )
            if call_key in self.committed_non_idempotent_calls:
                return DispatchCheckResult(
                    False, "duplicate_non_idempotent_call", witness.witness_id, call_hash
                )
            if witness.idempotency_key and witness.idempotency_key in self.committed_idempotency_keys:
                return DispatchCheckResult(
                    False, "duplicate_idempotency_key", witness.witness_id, call_hash
                )

        # Single-use consumption
        self.consumed_witnesses.add(witness.witness_id)
        if mark_committed:
            self.commit_seq += 1
            if not witness.idempotent:
                self.committed_non_idempotent_calls[call_key] = witness.witness_id
                if witness.idempotency_key:
                    self.committed_idempotency_keys.add(witness.idempotency_key)

        return DispatchCheckResult(True, "certified_dispatch", witness.witness_id, call_hash)
