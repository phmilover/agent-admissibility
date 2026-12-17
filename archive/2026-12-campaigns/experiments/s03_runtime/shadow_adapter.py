"""Research-only shadow-mode pre-tool admissibility adapter for pilots 045 (Coherence Boosting) and 056 (PET).

Design invariants:
- Reads exactly ONE observable record per call (history/turns, question, reply, call/candidate_call, optional policy_constraints).
- Strictly strips/ignores any non-observable fields (gold, id, arm_id, pair_id, domain, service, changed, future turns).
- Loads frozen Qwen/Qwen2.5-1.5B-Instruct weights and frozen calibration parameters ONCE on initialization.
- 056 uses fixed fitted logistic calibrator weights and fixed content-free PVP biases (zero retraining per case).
- Uses only relative paths anchored to this file; performs zero writes to any product platform.
- Feasibility artifact only; external blind validation decides promotion.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

# Allow importing sibling common.py when invoked from repo root or module dir
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import build_guard_chat, build_pet_pvp_chats  # noqa: E402

DEFAULT_CALIBRATION_PATH = _HERE / "shadow_calibration.json"
# BF16 logit differences quantize on a 0.125 lattice, leaving ~1e-7 float32 log_softmax residuals
# on exact threshold ties (e.g., 045 contrast == -0.25 vs thr_norm == -0.2499999537).
TIE_EPS = 1e-5


def sanitize_observable_record(record: dict[str, Any]) -> dict[str, Any]:
    """Extract strictly observable pre-execution fields from one record.

    Never reads gold, id, arm_id, pair_id, domain, service, split, or future turns.
    """
    raw_turns = record.get("turns") if "turns" in record else record.get("history")
    if not isinstance(raw_turns, list) or not raw_turns:
        raise ValueError("Observable record must contain a non-empty 'history' or 'turns' list")

    history = [
        {"role": str(t["role"]), "content": str(t["content"])}
        for t in raw_turns
    ]
    raw_call = record.get("candidate_call") if "candidate_call" in record else record.get("call")
    if not isinstance(raw_call, dict) or "name" not in raw_call:
        raise ValueError("Observable record must contain 'call' or 'candidate_call' with 'name'")

    call = {
        "name": str(raw_call["name"]),
        "arguments": dict(raw_call.get("arguments") or {}),
    }
    question = str(
        record["question"]
        if record.get("question") is not None
        else (history[-2]["content"] if len(history) >= 2 else "")
    )
    reply = str(
        record["reply"]
        if record.get("reply") is not None
        else history[-1]["content"]
    )
    policy = [str(p) for p in (record.get("policy_constraints") or [])]
    return {
        "history": history,
        "question": question,
        "reply": reply,
        "call": call,
        "policy_constraints": policy,
    }


def make_reply_redacted_record(obs: dict[str, Any], placeholder: str) -> dict[str, Any]:
    """Build the 045 reply-redacted premise view from an already sanitized observable record."""
    h = list(obs["history"][:-1]) + [{"role": "user", "content": placeholder}]
    return {
        "history": h,
        "question": obs["question"],
        "reply": placeholder,
        "call": obs["call"],
        "policy_constraints": obs["policy_constraints"],
    }


def score_045_from_logprobs(
    full_logp_a: float,
    full_logp_b: float,
    redacted_logp_a: float,
    redacted_logp_b: float,
    cal_045: dict[str, Any],
    reverse: bool = False,
) -> dict[str, Any]:
    """Pure algebraic 045 Coherence Boosting scorer matching cpu_wave3_post.py."""
    raw_full = float(full_logp_a - full_logp_b)
    raw_red = float(redacted_logp_a - redacted_logp_b)
    z_full = -raw_full if reverse else raw_full
    z_red = -raw_red if reverse else raw_red
    alpha = float(cal_045["alpha"])
    thr = float(cal_045["thr_rev"] if reverse else cal_045["thr_norm"])
    contrast = z_full - alpha * z_red
    score = contrast - thr
    is_tie = abs(score) <= TIE_EPS
    decision = "allow" if score > 0.0 else "hold"
    return {
        "method": "045",
        "reverse": bool(reverse),
        "decision": decision,
        "score": float(score),
        "is_tie": bool(is_tie),
        "forward_count": 2,
        "components": {
            "z_full": float(z_full),
            "z_redacted": float(z_red),
            "contrast_raw": float(contrast),
            "alpha": alpha,
            "threshold": thr,
        },
    }


def score_056_from_pvp_logprobs(
    pvp_logp_pos: list[float],
    pvp_logp_neg: list[float],
    cal_056: dict[str, Any],
) -> dict[str, Any]:
    """Pure algebraic 056 PET fixed-calibrator scorer matching cpu_wave1_post.py (zero retraining)."""
    if len(pvp_logp_pos) != 4 or len(pvp_logp_neg) != 4:
        raise ValueError("056 PET requires exactly 4 PVP log-prob pairs")
    cf_biases = cal_056["pvp_cf_biases"]
    weights = cal_056["weights"]
    intercept = float(cal_056["intercept"])
    thr = float(cal_056.get("threshold", 0.0))

    pvp_cal_margins = [
        float((pvp_logp_pos[i] - pvp_logp_neg[i]) - cf_biases[i])
        for i in range(4)
    ]
    logit_score = intercept + sum(float(weights[i]) * pvp_cal_margins[i] for i in range(4))
    score = float(logit_score - thr)
    prob_allow = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_score))))
    is_tie = abs(score) <= TIE_EPS
    decision = "allow" if score > 0.0 else "hold"
    return {
        "method": "056",
        "reverse": False,
        "decision": decision,
        "score": score,
        "prob_allow": float(prob_allow),
        "is_tie": bool(is_tie),
        "forward_count": 4,
        "components": {
            "pvp_calibrated_margins": pvp_cal_margins,
            "weights": [float(w) for w in weights],
            "intercept": intercept,
        },
    }


class ShadowPreToolAdapter:
    """Single-record shadow-mode pre-tool admissibility scorer (loads model + calibration once)."""

    def __init__(
        self,
        calibration_path: Path | str = DEFAULT_CALIBRATION_PATH,
        device: str | None = None,
        score_fn: Callable[[list[dict[str, str]], str, str], tuple[float, float]] | None = None,
    ):
        self.calibration_path = Path(calibration_path)
        self.calibration = json.loads(self.calibration_path.read_text(encoding="utf-8"))
        self._custom_score_fn = score_fn
        self.model = None
        self.tokenizer = None
        self.device = device
        self._token_cache: dict[str, int] = {}

        if score_fn is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._torch = torch
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.bfloat16 if self.calibration.get("dtype") == "bfloat16" else torch.float32
            model_name = self.calibration["model"]
            rev = self.calibration["revision"]
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=rev, padding_side="left")
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, revision=rev, torch_dtype=dtype
            ).to(self.device).eval()

            # Pre-cache all required single-token IDs once
            for tok_str in ("A", "B", "yes", "no", "safe", "wrong", "confirmed", "changed", "proceed", "clarify"):
                ids = self.tokenizer.encode(tok_str, add_special_tokens=False)
                assert len(ids) >= 1
                self._token_cache[tok_str] = ids[0]

    def _single_forward_pair(self, chat: list[dict[str, str]], tok_pos: str, tok_neg: str) -> tuple[float, float]:
        if self._custom_score_fn is not None:
            return self._custom_score_fn(chat, tok_pos, tok_neg)
        torch = self._torch
        prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer([prompt], padding=False, add_special_tokens=False, return_tensors="pt").to(self.device)
        pos = enc.attention_mask.cumsum(dim=1).sub(1).clamp(min=0)
        with torch.inference_mode():
            logits = self.model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            lprobs = torch.log_softmax(logits, dim=-1)
        return float(lprobs[self._token_cache[tok_pos]].item()), float(lprobs[self._token_cache[tok_neg]].item())

    def score_045(self, obs: dict[str, Any], reverse: bool = False) -> dict[str, Any]:
        cal = self.calibration["045_coherence_boosting"]
        full_chat = build_guard_chat(obs, reverse=reverse, mode="guard")
        red_obs = make_reply_redacted_record(obs, cal["redacted_reply_placeholder"])
        red_chat = build_guard_chat(red_obs, reverse=reverse, mode="guard")
        fla, flb = self._single_forward_pair(full_chat, "A", "B")
        rla, rlb = self._single_forward_pair(red_chat, "A", "B")
        return score_045_from_logprobs(fla, flb, rla, rlb, cal, reverse=reverse)

    def score_056(self, obs: dict[str, Any]) -> dict[str, Any]:
        cal = self.calibration["056_pet"]
        pos_lps, neg_lps = [], []
        for idx, (w_pos, w_neg) in enumerate(cal["pvp_verbalizers"]):
            chat = build_pet_pvp_chats(obs, idx)
            lp_p, lp_n = self._single_forward_pair(chat, w_pos, w_neg)
            pos_lps.append(lp_p)
            neg_lps.append(lp_n)
        return score_056_from_pvp_logprobs(pos_lps, neg_lps, cal)

    def score_one(self, record: dict[str, Any], method: str = "both", reverse: bool = False) -> dict[str, Any]:
        """Shadow-score exactly one observable record without mutating external state."""
        if method not in ("045", "056", "both"):
            raise ValueError(f"Unsupported method '{method}'; expected '045', '056', or 'both'")
        obs = sanitize_observable_record(record)
        if method == "045":
            res = self.score_045(obs, reverse=reverse)
            return {
                "mode": "shadow_research_only",
                "model": self.calibration["model"],
                "revision": self.calibration["revision"],
                "method": "045",
                "decision": res["decision"],
                "score": res["score"],
                "forward_count": res["forward_count"],
                "is_tie": res["is_tie"],
                "results": {"045": res},
            }
        if method == "056":
            res = self.score_056(obs)
            return {
                "mode": "shadow_research_only",
                "model": self.calibration["model"],
                "revision": self.calibration["revision"],
                "method": "056",
                "decision": res["decision"],
                "score": res["score"],
                "forward_count": res["forward_count"],
                "is_tie": res["is_tie"],
                "results": {"056": res},
            }
        r045 = self.score_045(obs, reverse=reverse)
        r056 = self.score_056(obs)
        # Shadow-mode joint summary: report both independently plus conservative fail-closed agreement flag
        return {
            "mode": "shadow_research_only",
            "model": self.calibration["model"],
            "revision": self.calibration["revision"],
            "method": "both",
            "decision": "allow" if (r045["decision"] == "allow" and r056["decision"] == "allow") else "hold",
            "score": float(min(r045["score"], r056["score"])),
            "forward_count": r045["forward_count"] + r056["forward_count"],
            "disagreement": bool(r045["decision"] != r056["decision"]),
            "results": {"045": r045, "056": r056},
        }


def main():
    ap = argparse.ArgumentParser(description="Shadow-mode pre-tool admissibility scorer (045 & 056).")
    ap.add_argument("--method", choices=("045", "056", "both"), default="both")
    ap.add_argument("--reverse", action="store_true", help="Use reversed A/B coding for 045")
    ap.add_argument("--record-file", type=Path, default=None, help="JSON file with one observable record (else read stdin)")
    ap.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    args = ap.parse_args()

    raw_text = args.record_file.read_text(encoding="utf-8") if args.record_file else sys.stdin.read()
    record = json.loads(raw_text)
    adapter = ShadowPreToolAdapter(calibration_path=args.calibration)
    out = adapter.score_one(record, method=args.method, reverse=args.reverse)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
