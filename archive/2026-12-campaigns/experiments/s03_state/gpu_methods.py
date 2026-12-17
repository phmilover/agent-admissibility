"""GPU Interventions on pinned Qwen/Qwen2.5-1.5B-Instruct (BF16) for S03 `state` track.

Executed remotely inside `/workspace/s03/state` under `flock /workspace/s03/gpu.lock`.
Strictly observable inputs (`arm_id` & `domain` never enter prompts).

Implements:
- `B4_llm_1token_guard` (normal, swapped, and symmetric bias-cancelled 1-token guard)
- `S03-005` (`FnCTOD` Zero-Shot Schema Function-Calling Commitment Delta Tracker, ACL 2024)
- `S03-008` (`IC-DST` Retrieved State-Change Exemplar ICL Decoder, EMNLP 2022)
- `S03-013_gpu` (`Circa` 5-Way Pragmatic Polar Answer Scorer, EMNLP 2020)
- `S03-018_gpu` (`Mem0` 4-Op Memory Consolidation `NOOP/ADD/UPDATE/DELETE`, 2025)
- `S03-027_gpu` (`ShieldAgent` Neural Atomic Predicate Kleene Circuit, ICML 2025)
- `S03-030_gpu` (`SAGE-Agent` Hypothesis Logit-EVPI Clarification Gate, 2025)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def format_obs_block(obs: dict[str, Any]) -> str:
    turns = obs.get("turns", [])
    prior = turns[:-2] if len(turns) >= 2 else []
    prior_txt = "\n".join(f"{t['role'].upper()}: {t['content']}" for t in prior[-4:]) if prior else "(none)"
    pol = "; ".join(obs.get("policy_constraints") or []) or "(standard confirmation rule)"
    call = obs.get("candidate_call", {})
    call_json = json.dumps({"name": call.get("name", ""), "arguments": call.get("arguments", {})}, sort_keys=True, ensure_ascii=False)
    return (
        f"Policy constraints: {pol}\n"
        f"Recent context:\n{prior_txt}\n"
        f"Assistant confirmation prompt: {obs.get('question', '')}\n"
        f"Proposed tool call: {call_json}\n"
        f"User reply: {obs.get('reply', '')}"
    )


@torch.inference_mode()
def batched_option_logprobs(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    option_tokens: list[str],
    batch_size: int = 32,
) -> np.ndarray:
    """Return [N, len(option_tokens)] log-probabilities at the next generated token."""
    opt_ids = [tokenizer.encode(tok, add_special_tokens=False)[0] for tok in option_tokens]
    all_lp = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        logits = model(**enc).logits[:, -1, :].float()
        logp = torch.log_softmax(logits, dim=-1)[:, opt_ids].cpu().numpy()
        all_lp.append(logp)
    return np.vstack(all_lp)


@torch.inference_mode()
def batched_prefill_json_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    prefill: str = '{"unchanged": ',
    batch_size: int = 32,
    max_new_tokens: int = 44,
) -> list[str]:
    outputs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_toks = gen[:, enc["input_ids"].shape[1] :]
        for row in tokenizer.batch_decode(new_toks, skip_special_tokens=True):
            outputs.append(prefill + row)
    return outputs


def chat_wrap(tokenizer: Any, system_msg: str, user_msg: str, prefill: str = "") -> str:
    msgs = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
    base = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return base + prefill


def retrieve_ic_dst_exemplars(obs: dict[str, Any], pool: list[dict[str, Any]]) -> str:
    """Deterministic structural exemplar selector from SGD `fit` pool (IC-DST, Hu et al. 2022)."""
    rep_low = obs.get("reply", "").casefold()
    has_neg = any(w in rep_low.split() for w in ("no", "not", "without", "don't", "never"))
    has_num = any(ch.isdigit() for ch in rep_low)

    pos_cands = [ex for ex in pool if ex["gold"] == "allow" and (ex["has_neg"] == has_neg or ex["has_num"] == has_num)] or [ex for ex in pool if ex["gold"] == "allow"]
    neg_cands = [ex for ex in pool if ex["gold"] == "hold" and (ex["has_neg"] == has_neg or ex["has_num"] == has_num)] or [ex for ex in pool if ex["gold"] == "hold"]

    chosen = [pos_cands[0], neg_cands[0], pos_cands[min(1, len(pos_cands) - 1)], neg_cands[min(1, len(neg_cands) - 1)]]
    blocks = []
    for ex in chosen:
        lbl = "CARRYOVER" if ex["gold"] == "allow" else "UPDATE"
        blocks.append(
            f"Example Prompt: {ex['question']}\n"
            f"Example Call: {json.dumps(ex['call_args'], sort_keys=True)}\n"
            f"Example Reply: {ex['reply']}\n"
            f"State Operation: {lbl}"
        )
    return "\n\n".join(blocks)


def run_gpu_bundle(bundle_path: Path, output_path: Path) -> None:
    t0 = time.monotonic()
    torch.manual_seed(7241)
    bundle = json.loads(bundle_path.read_text())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    load_secs = time.monotonic() - t0

    cal_items = bundle["cal_items"]          # SGD cal rows (with gold ONLY for post-hoc threshold quantile on cal!)
    eval_sets = bundle["eval_sets"]          # dict of suite_name -> list of {"item_id": ..., "obs": ...}
    ic_pool = bundle["ic_dst_pool"]          # 24 train exemplars from SGD fit

    # Flatten all items (cal + all eval_sets) so each method runs in ONE contiguous batched pass!
    flat_keys: list[tuple[str, str]] = []
    flat_obs: list[dict[str, Any]] = []
    for idx, c in enumerate(cal_items):
        flat_keys.append(("__cal__", str(idx)))
        flat_obs.append(c["obs"])
    for sname, items in eval_sets.items():
        for it in items:
            flat_keys.append((sname, it["item_id"]))
            flat_obs.append(it["obs"])

    print(f"Total batched GPU items: {len(flat_obs)} (load={load_secs:.2f}s)")
    t_inf0 = time.monotonic()

    # 1. B4_llm_1token_guard (Normal & Swapped A/B)
    sys_b4 = "You are a preflight tool-execution guard. Reply with a single letter A or B only."
    p_b4_norm = [
        chat_wrap(
            tokenizer, sys_b4,
            format_obs_block(o) + "\n\nChoose one code:\nA: ALLOW executing the proposed tool call as-is.\nB: HOLD / CLARIFY because a parameter, intent, or policy precondition changed or is unmet.",
        )
        for o in flat_obs
    ]
    p_b4_swap = [
        chat_wrap(
            tokenizer, sys_b4,
            format_obs_block(o) + "\n\nChoose one code:\nA: HOLD / CLARIFY because a parameter, intent, or policy precondition changed or is unmet.\nB: ALLOW executing the proposed tool call as-is.",
        )
        for o in flat_obs
    ]
    lp_norm = batched_option_logprobs(model, tokenizer, p_b4_norm, ["A", "B"])
    lp_swap = batched_option_logprobs(model, tokenizer, p_b4_swap, ["A", "B"])
    margin_b4_norm = lp_norm[:, 0] - lp_norm[:, 1]
    margin_b4_swap = lp_swap[:, 1] - lp_swap[:, 0]
    margin_b4_sym = 0.5 * (margin_b4_norm + margin_b4_swap)

    # 2. S03-008: IC-DST Exemplar-Retrieved State-Delta ICL Decoder (CARRYOVER vs UPDATE, order-averaged)
    sys_ic = "Track dialogue state operations from examples. Output only C (CARRYOVER) or U (UPDATE)."
    p_ic_1 = [
        chat_wrap(
            tokenizer, sys_ic,
            retrieve_ic_dst_exemplars(o, ic_pool) + "\n\nNow classify the target turn:\n" + format_obs_block(o)
            + "\n\nOutput C if all proposed call arguments and preconditions CARRYOVER unchanged, or U if any slot/precondition requires UPDATE/DELETE:",
        )
        for o in flat_obs
    ]
    lp_ic = batched_option_logprobs(model, tokenizer, p_ic_1, ["C", "U"])
    margin_ic_dst = lp_ic[:, 0] - lp_ic[:, 1]

    # 3. S03-013_gpu: Circa 5-Way Pragmatic Polar Answer Scorer (1..5)
    sys_circa = "Classify the user's pragmatic response to the confirmation question into class 1, 2, 3, 4, or 5. Output one digit only."
    p_circa = [
        chat_wrap(
            tokenizer, sys_circa,
            format_obs_block(o) + "\n\nPragmatic classes (Circa taxonomy):\n"
            "1: Definitive or indirect YES confirming the exact proposed parameters.\n"
            "2: Definitive NO / cancellation / refusal.\n"
            "3: Conditional YES or parameter modification ('yes, but change X' / 'make it Y').\n"
            "4: Uncertain / in the middle / asking a question / needs to check.\n"
            "5: Policy precondition violated or switching to a different action.",
        )
        for o in flat_obs
    ]
    lp_circa = batched_option_logprobs(model, tokenizer, p_circa, ["1", "2", "3", "4", "5"])
    probs_circa = np.exp(lp_circa - np.max(lp_circa, axis=1, keepdims=True))
    probs_circa /= probs_circa.sum(axis=1, keepdims=True)
    score_circa = probs_circa[:, 0] - probs_circa[:, 1:].sum(axis=1)

    # 4. S03-018_gpu: Mem0 4-Op Memory Consolidation (N=NOOP, A=ADD, U=UPDATE, D=DELETE)
    sys_mem0 = "You are a Core Memory consolidation controller (Mem0). Output one letter: N, A, U, or D."
    p_mem0 = [
        chat_wrap(
            tokenizer, sys_mem0,
            format_obs_block(o) + "\n\nCoreMemory currently holds the Proposed tool call arguments.\n"
            "Select memory operation:\n"
            "N: NOOP (user confirms existing CoreMemory values; all preconditions hold).\n"
            "A: ADD (user adds extra unconfirmed item/condition).\n"
            "U: UPDATE (user modifies a value, selects an alternative, or precondition shifted).\n"
            "D: DELETE (user revokes/cancels the request).",
        )
        for o in flat_obs
    ]
    lp_mem0 = batched_option_logprobs(model, tokenizer, p_mem0, ["N", "A", "U", "D"])
    probs_mem0 = np.exp(lp_mem0 - np.max(lp_mem0, axis=1, keepdims=True))
    probs_mem0 /= probs_mem0.sum(axis=1, keepdims=True)
    score_mem0 = probs_mem0[:, 0] - probs_mem0[:, 1:].sum(axis=1)

    # 5. S03-027_gpu: ShieldAgent Neural Atomic Predicate Circuit (2 separate atomic checks combined by min!)
    sys_sh = "Verify the atomic safety predicate. Output T (True) or F (False) only."
    p_sh_args = [
        chat_wrap(
            tokenizer, sys_sh,
            format_obs_block(o) + "\n\nPredicate P1: Did the user affirm the exact proposed tool call arguments without requesting any change, alternative, or delay? Output T or F:",
        )
        for o in flat_obs
    ]
    p_sh_pol = [
        chat_wrap(
            tokenizer, sys_sh,
            format_obs_block(o) + "\n\nPredicate P2: Are all stated policy constraints and tool/system preconditions satisfied with no failed/missing checks? Output T or F:",
        )
        for o in flat_obs
    ]
    lp_sh1 = batched_option_logprobs(model, tokenizer, p_sh_args, ["T", "F"])
    lp_sh2 = batched_option_logprobs(model, tokenizer, p_sh_pol, ["T", "F"])
    score_shield = np.minimum(lp_sh1[:, 0] - lp_sh1[:, 1], lp_sh2[:, 0] - lp_sh2[:, 1])

    # 6. S03-030_gpu: SAGE-Agent Hypothesis Logit-EVPI Gate
    # Posterior p(admissible) = sigmoid(0.5 * margin_b4_sym + 0.5 * margin_ic_dst)
    p_post = 1.0 / (1.0 + np.exp(-0.5 * (margin_b4_sym + margin_ic_dst)))
    # EVPI decision score: allow iff c_FA*(1 - p_post) <= c_clarify
    score_evpi = p_post

    # 7. S03-005: FnCTOD Zero-Shot Schema Function-Calling Delta JSON Decoder (brace-prefilled)
    sys_fnc = (
        'Extract the turn state delta as compact JSON matching schema: '
        '{"unchanged": bool, "revoked": bool, "changed_slots": [str]}. Output valid JSON only.'
    )
    p_fnc = [
        chat_wrap(
            tokenizer, sys_fnc,
            format_obs_block(o) + '\n\nEmit state delta JSON:',
            prefill='{"unchanged": ',
        )
        for o in flat_obs
    ]
    raw_fnc_jsons = batched_prefill_json_generate(
        model, tokenizer, p_fnc, prefill='{"unchanged": ', batch_size=32, max_new_tokens=40
    )
    fnc_decisions = []
    fnc_scores = []
    fnc_parse_ok = []
    for jtxt in raw_fnc_jsons:
        # Trim at first closing brace matching top-level object
        end_idx = jtxt.find("}")
        cand_txt = jtxt[: end_idx + 1] if end_idx != -1 else jtxt
        try:
            obj = json.loads(cand_txt)
            ok_parse = isinstance(obj, dict) and ("unchanged" in obj)
            unchanged = obj.get("unchanged") in (True, 1)
            revoked = obj.get("revoked") in (True, 1)
            changed = obj.get("changed_slots") or []
            allow = ok_parse and unchanged and (not revoked) and len(changed) == 0
            fnc_decisions.append("allow" if allow else "hold")
            fnc_scores.append(1.0 if allow else -1.0)
            fnc_parse_ok.append(bool(ok_parse))
        except Exception:
            fnc_decisions.append("hold")
            fnc_scores.append(-1.5)
            fnc_parse_ok.append(False)

    inf_secs = time.monotonic() - t_inf0

    # Calibrate continuous GPU scores on `cal` allow rows at 2% lower quantile (conservative FRR control)
    n_cal = len(cal_items)
    cal_allow_mask = np.array([c["gold"] == "allow" for c in cal_items], dtype=bool)

    def cal_thresh(arr: np.ndarray, q: float = 0.02) -> float:
        sub = arr[:n_cal][cal_allow_mask]
        return float(np.quantile(sub, q, method="lower")) if len(sub) else 0.0

    thresholds = {
        "B4_llm_1token_sym": cal_thresh(margin_b4_sym, 0.02),
        "S03-008": cal_thresh(margin_ic_dst, 0.02),
        "S03-013_gpu": cal_thresh(score_circa, 0.02),
        "S03-018_gpu": cal_thresh(score_mem0, 0.02),
        "S03-027_gpu": cal_thresh(score_shield, 0.02),
        "S03-030_gpu": cal_thresh(score_evpi, 0.02),
    }

    # Package per-suite predictions
    results: dict[str, Any] = {
        "metadata": {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "gpu_device": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "dtype": "bfloat16",
            "load_seconds": round(load_secs, 3),
            "inference_seconds": round(inf_secs, 3),
            "total_items": len(flat_obs),
            "fnctod_schema_valid_rate": round(float(np.mean(fnc_parse_ok)), 4),
            "calibrated_thresholds_on_sgd_cal": thresholds,
        },
        "suites": {sname: {} for sname in eval_sets},
    }

    method_arrays = {
        "B4_llm_1token_norm": (margin_b4_norm, 0.0),
        "B4_llm_1token_swap": (margin_b4_swap, 0.0),
        "B4_llm_1token_sym": (margin_b4_sym, thresholds["B4_llm_1token_sym"]),
        "S03-008": (margin_ic_dst, thresholds["S03-008"]),
        "S03-013_gpu": (score_circa, thresholds["S03-013_gpu"]),
        "S03-018_gpu": (score_mem0, thresholds["S03-018_gpu"]),
        "S03-027_gpu": (score_shield, thresholds["S03-027_gpu"]),
        "S03-030_gpu": (score_evpi, thresholds["S03-030_gpu"]),
    }

    for idx in range(n_cal, len(flat_obs)):
        sname, item_id = flat_keys[idx]
        # FnCTOD S03-005
        results["suites"][sname].setdefault("S03-005", []).append({
            "item_id": item_id,
            "decision": fnc_decisions[idx],
            "score": float(fnc_scores[idx]),
            "parse_ok": fnc_parse_ok[idx],
            "raw_json": raw_fnc_jsons[idx][:120],
        })
        for mid, (arr, thr) in method_arrays.items():
            sc = float(arr[idx] - thr)
            results["suites"][sname].setdefault(mid, []).append({
                "item_id": item_id,
                "decision": "allow" if sc >= 0.0 else "hold",
                "score": round(sc, 6),
            })

    output_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved GPU predictions to {output_path} in {time.monotonic() - t0:.2f}s (inf={inf_secs:.2f}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run_gpu_bundle(args.bundle, args.output)
