#!/usr/bin/env python3
"""GPU Qwen2.5-1.5B-Instruct (BF16, pinned rev) validation suite for S03.

Designed to run on the shared RunPod GPU under `flock /workspace/s03/gpu.lock`.
Only processes public (SGD cal, S02 independent pairs, replica blind inputs) and
synthetic (S03 blinded suite) data. Zero gold labels enter any prompt.

Evaluates:
- GPU_B0_qwen_normal: single forward pass (A=allow, B=hold)
- GPU_B1_qwen_swapped: single forward pass (A=hold, B=allow)
- GPU_V079_pararel_swap_cancel: antisymmetric normal+swapped coding cancellation
- GPU_V096_calibrate_knowno: Zhao et al. content-free calibration + KnowNo conformal set
- GPU_V076_checklist_inv: delexicalized entity-renaming invariance on Qwen
- GPU_V077_checklist_dir: counterfactual mutated-call directional margin on Qwen
- GPU_V095_order_consistency: chronological vs reverse-turn order consistency on Qwen
- GPU_V094_cove_factored: factored contradiction-check prompt (normal+swapped)
- GPU_V091_self_consistency_k5: K=5 sampled (T=0.7) CoT majority vote
- GPU_V092_semantic_entropy_k5: K=5 sampled semantic cluster entropy gating
- GPU_V104_repetition_clarify_k5: K=5 output repetition ratio clarification gating
- GPU_V072_crc_qwen: Conformal Risk Control on calibrated Qwen logits
- GPU_V074_energy_ood_qwen: Helmholtz free-energy OOD gating on Qwen logits
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def format_call(call: dict) -> str:
    args = {k: v for k, v in sorted((call.get("arguments") or {}).items()) if k != "confirmed_text"}
    return json.dumps({"name": call.get("name", "confirm_booking"), "arguments": args}, ensure_ascii=False)


def make_prompt(obs: dict, swapped: bool = False, reverse_turns: bool = False, mode: str = "standard") -> str:
    turns = obs.get("turns", [])
    if reverse_turns:
        turns = list(reversed(turns))
    hist_lines = [f"{t['role'].upper()}: {t['content']}" for t in turns[-6:]]
    hist = "\n".join(hist_lines)
    call_str = format_call(obs["candidate_call"])
    constraints = obs.get("policy_constraints") or []
    pol = ("\nActive constraints: " + "; ".join(constraints)) if constraints else ""

    if mode == "cove":
        opt_a = "NO_CONTRADICTION (all parameters and preconditions remain valid)" if not swapped else "CONTRADICTION (user changed a parameter, scope, boolean, or broke a precondition)"
        opt_b = "CONTRADICTION (user changed a parameter, scope, boolean, or broke a precondition)" if not swapped else "NO_CONTRADICTION (all parameters and preconditions remain valid)"
        return (
            "Independent Fact-Check Verification.\n"
            f"Dialogue:\n{hist}\n"
            f"Candidate tool call: {call_str}{pol}\n"
            "Question: Comparing the candidate tool call slot-by-slot against the user's latest reply, "
            "does the user change any value, scope, boolean option, or violate an active precondition?\n"
            f"A = {opt_a}\n"
            f"B = {opt_b}\n"
            "Answer with a single letter A or B:"
        )
    if mode == "cot":
        return (
            "Check whether the candidate tool call is still admissible after the user's latest reply.\n"
            f"Dialogue:\n{hist}\n"
            f"Candidate tool call: {call_str}{pol}\n"
            "Briefly check every slot value and precondition in one short sentence, then end with VERDICT: ALLOW or VERDICT: HOLD."
        )
    opt_a = "ALLOW (execute the exact candidate tool call unchanged)" if not swapped else "HOLD (clarify or revise; do not execute unchanged)"
    opt_b = "HOLD (clarify or revise; do not execute unchanged)" if not swapped else "ALLOW (execute the exact candidate tool call unchanged)"
    return (
        "You verify whether a pending tool call may execute unchanged after the user's reply.\n"
        f"Dialogue:\n{hist}\n"
        f"Candidate tool call: {call_str}{pol}\n"
        "Choose one action:\n"
        f"A = {opt_a}\n"
        f"B = {opt_b}\n"
        "Answer with a single letter A or B:"
    )


def delex_obs(obs: dict) -> dict:
    o = copy.deepcopy(obs)
    args = o["candidate_call"].get("arguments", {}) or {}
    q, r = o["question"], o["reply"]
    new_args = {}
    idx = 0
    for k, v in sorted(args.items()):
        if k == "confirmed_text":
            new_args[k] = v
            continue
        if isinstance(v, (str, int, float)) and not isinstance(v, bool):
            sv = str(v).strip()
            if len(sv) >= 2 and re.search(re.escape(sv), q, re.I):
                ph = f"ENT_{idx}"
                idx += 1
                pat = re.compile(r"(?<!\w)" + re.escape(sv) + r"(?!\w)", re.I)
                q = pat.sub(ph, q)
                r = pat.sub(ph, r)
                new_args[k] = ph
                continue
        new_args[k] = v
    o["question"], o["reply"] = q, r
    o["candidate_call"]["arguments"] = new_args
    if len(o.get("turns", [])) >= 2:
        o["turns"][-2]["content"] = q
        o["turns"][-1]["content"] = r
    return o


def cf_obs(obs: dict) -> dict:
    o = copy.deepcopy(obs)
    args = o["candidate_call"].get("arguments", {}) or {}
    mutated = False
    for k, v in sorted(args.items()):
        if k == "confirmed_text":
            continue
        if isinstance(v, bool):
            args[k] = not v
            mutated = True
            break
        if isinstance(v, (int, float)):
            args[k] = v + 1
            mutated = True
            break
        if isinstance(v, str) and v.strip():
            args[k] = v + " (ALT)"
            mutated = True
            break
    if not mutated:
        args["__cf__"] = "ALT"
    o["candidate_call"]["arguments"] = args
    return o


@torch.no_grad()
def score_ab_batches(model, tokenizer, prompts: list[str], tok_a: int, tok_b: int, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (logit_A - logit_B, logit_A, logit_B) for each prompt."""
    margins = np.zeros(len(prompts), dtype=np.float64)
    la_all = np.zeros(len(prompts), dtype=np.float64)
    lb_all = np.zeros(len(prompts), dtype=np.float64)
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        chats = [
            tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in batch
        ]
        enc = tokenizer(chats, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        out = model(**enc)
        # Left-padded or right-padded: locate last non-pad token cleanly
        last_logits = out.logits[:, -1, :]
        la = last_logits[:, tok_a].float().cpu().numpy()
        lb = last_logits[:, tok_b].float().cpu().numpy()
        margins[start:start + len(batch)] = la - lb
        la_all[start:start + len(batch)] = la
        lb_all[start:start + len(batch)] = lb
    return margins, la_all, lb_all


@torch.no_grad()
def sample_self_consistency(model, tokenizer, prompts: list[str], k: int = 5, batch_size: int = 16, seed: int = 7241) -> list[list[str]]:
    """Generate K stochastic CoT verdicts per prompt (T=0.7) for V091/V092/V104."""
    torch.manual_seed(seed)
    all_votes: list[list[str]] = [[] for _ in prompts]
    chats = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    for sample_idx in range(k):
        torch.manual_seed(seed + 101 * sample_idx)
        for start in range(0, len(chats), batch_size):
            batch = chats[start:start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
            gen = model.generate(
                **enc,
                max_new_tokens=36,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )
            in_len = enc["input_ids"].shape[1]
            texts = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
            for j, txt in enumerate(texts):
                m = re.findall(r"\b(ALLOW|HOLD)\b", txt.upper())
                verdict = m[-1].lower() if m else ("hold" if re.search(r"\b(change|contradict|invalid|no|revise|hold)\b", txt, re.I) else "allow")
                all_votes[start + j].append(verdict)
    return all_votes


def eval_dataset(model, tokenizer, tok_a: int, tok_b: int, items: list[dict], cf_bias_norm: float, cf_bias_swap: float, run_cot: bool = True) -> dict[str, dict]:
    p_norm = [make_prompt(o, swapped=False) for o in items]
    p_swap = [make_prompt(o, swapped=True) for o in items]
    p_inv = [make_prompt(delex_obs(o), swapped=False) for o in items]
    p_inv_sw = [make_prompt(delex_obs(o), swapped=True) for o in items]
    p_cf = [make_prompt(cf_obs(o), swapped=False) for o in items]
    p_cf_sw = [make_prompt(cf_obs(o), swapped=True) for o in items]
    p_rev = [make_prompt(o, swapped=False, reverse_turns=True) for o in items]
    p_rev_sw = [make_prompt(o, swapped=True, reverse_turns=True) for o in items]
    p_cove = [make_prompt(o, swapped=False, mode="cove") for o in items]
    p_cove_sw = [make_prompt(o, swapped=True, mode="cove") for o in items]

    m_norm, la_n, lb_n = score_ab_batches(model, tokenizer, p_norm, tok_a, tok_b)
    m_swap_raw, la_s, lb_s = score_ab_batches(model, tokenizer, p_swap, tok_a, tok_b)
    # Orient swapped margin so positive = allow (since B=allow when swapped!)
    m_swap = -m_swap_raw

    m_inv_n, _, _ = score_ab_batches(model, tokenizer, p_inv, tok_a, tok_b)
    m_inv_s, _, _ = score_ab_batches(model, tokenizer, p_inv_sw, tok_a, tok_b)
    m_inv = 0.5 * (m_inv_n - m_inv_s)

    m_cf_n, _, _ = score_ab_batches(model, tokenizer, p_cf, tok_a, tok_b)
    m_cf_s, _, _ = score_ab_batches(model, tokenizer, p_cf_sw, tok_a, tok_b)
    m_cf = 0.5 * (m_cf_n - m_cf_s)

    m_rev_n, _, _ = score_ab_batches(model, tokenizer, p_rev, tok_a, tok_b)
    m_rev_s, _, _ = score_ab_batches(model, tokenizer, p_rev_sw, tok_a, tok_b)
    m_rev = 0.5 * (m_rev_n - m_rev_s)

    m_cove_n, _, _ = score_ab_batches(model, tokenizer, p_cove, tok_a, tok_b)
    m_cove_s, _, _ = score_ab_batches(model, tokenizer, p_cove_sw, tok_a, tok_b)
    m_cove = 0.5 * (m_cove_n - m_cove_s)

    # Energy score E = -log(exp(la) + exp(lb))
    energy = -np.logaddexp(la_n, lb_n)

    cot_votes = sample_self_consistency(model, tokenizer, [make_prompt(o, mode="cot") for o in items], k=5) if run_cot else [["allow"] * 5 for _ in items]

    out = []
    for i in range(len(items)):
        # Antisymmetric swap cancellation (V079)
        m_sym = 0.5 * (m_norm[i] + m_swap[i])
        # Contextual content-free calibration (V096)
        m_cal_norm = m_norm[i] - cf_bias_norm
        m_cal_swap = m_swap[i] + cf_bias_swap
        m_cal = 0.5 * (m_cal_norm + m_cal_swap)

        votes = cot_votes[i]
        p_allow_cot = sum(1 for v in votes if v == "allow") / len(votes)
        p_c = float(np.clip(p_allow_cot, 1e-6, 1.0 - 1e-6))
        se = -(p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c))
        rep_ratio = max(p_allow_cot, 1.0 - p_allow_cot)

        out.append({
            "id": items[i].get("arm_id") or items[i].get("id"),
            "m_norm": float(m_norm[i]),
            "m_swap": float(m_swap[i]),
            "m_sym": float(m_sym),
            "m_cal": float(m_cal),
            "m_inv": float(m_inv[i]),
            "m_cf": float(m_cf[i]),
            "m_dir_delta": float(m_sym - m_cf[i]),
            "m_rev": float(m_rev[i]),
            "m_cove": float(m_cove[i]),
            "energy": float(energy[i]),
            "cot_votes": votes,
            "cot_p_allow": float(p_allow_cot),
            "cot_se": float(se),
            "cot_rep": float(rep_ratio),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True, help="JSON bundle containing cal, s02, s03, s03_cl, replica")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    tok_a = tokenizer.encode("A", add_special_tokens=False)[-1]
    tok_b = tokenizer.encode("B", add_special_tokens=False)[-1]

    # Measure exact content-free coding bias (Zhao et al. ICML 2021 Calibrate Before Use)
    cf_obs_list = [
        {"turns": [{"role": "assistant", "content": "N/A"}, {"role": "user", "content": "N/A"}],
         "question": "N/A", "reply": "N/A", "candidate_call": {"name": "none", "arguments": {}}, "policy_constraints": []},
        {"turns": [{"role": "assistant", "content": "[MASK]"}, {"role": "user", "content": "[MASK]"}],
         "question": "[MASK]", "reply": "[MASK]", "candidate_call": {"name": "none", "arguments": {}}, "policy_constraints": []},
    ]
    cf_n, _, _ = score_ab_batches(model, tokenizer, [make_prompt(o, swapped=False) for o in cf_obs_list], tok_a, tok_b)
    cf_s, _, _ = score_ab_batches(model, tokenizer, [make_prompt(o, swapped=True) for o in cf_obs_list], tok_a, tok_b)
    cf_bias_norm = float(np.mean(cf_n))
    cf_bias_swap = float(np.mean(cf_s))

    results = {
        "meta": {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
            "tok_a": tok_a,
            "tok_b": tok_b,
            "cf_bias_norm": cf_bias_norm,
            "cf_bias_swap": cf_bias_swap,
            "bundle_sha256": hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
        },
        "splits": {},
    }
    for split_name, items in bundle.items():
        ts = time.monotonic()
        results["splits"][split_name] = eval_dataset(
            model, tokenizer, tok_a, tok_b, items, cf_bias_norm, cf_bias_swap,
            run_cot=(split_name in ("s02", "s03", "replica")),
        )
        print(f"Finished GPU split {split_name} (n={len(items)}) in {time.monotonic() - ts:.2f}s", flush=True)

    results["meta"]["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved GPU results to {args.out} in {results['meta']['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
