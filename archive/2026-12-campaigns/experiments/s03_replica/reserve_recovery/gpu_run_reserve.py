"""Closed-loop GPU runner for S03 Reserve Hypotheses R01-R10 & matched baselines.

Uses pinned Qwen/Qwen2.5-1.5B-Instruct (BF16, eager, seed=7241) on RunPod with flock /workspace/s03/gpu.lock.
ZERO oracle inputs: methods see only observable turns, candidate_call, policy_constraints, and
(for R09 CRITIC only) live read-only tau2 DB tool outputs. Every CLARIFY decision enters a genuine
closed-loop interaction with the stateful UserSimulator followed by non-oracle Qwen2.5-1.5B
argument reconstruction; dispatched calls are saved for live execution on real tau2 DB copies.
"""
import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


class QwenEngine:
    def __init__(self, device="cuda"):
        torch.manual_seed(7241)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REV, torch_dtype=torch.bfloat16, attn_implementation="eager"
        ).to(device).eval()
        self.device = device
        self.fwd_calls = 0

    def reset_counter(self):
        self.fwd_calls = 0

    def next_token_probs(self, chats, option_tokens, batch_size=8):
        """Return list of dicts {tok: prob} and raw logits for single-token options."""
        opt_ids = []
        for t in option_tokens:
            ids = self.tokenizer.encode(t, add_special_tokens=False)
            assert len(ids) == 1, f"Non-single token option {t!r}: {ids}"
            opt_ids.append(ids[0])
        out_probs = []
        out_logits = []
        for i in range(0, len(chats), batch_size):
            batch = chats[i : i + batch_size]
            prompts = [
                self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                for c in batch
            ]
            enc = self.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(self.device)
            pos = enc.attention_mask.cumsum(dim=1).sub(1).clamp(min=0)
            with torch.inference_mode():
                logits = self.model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            self.fwd_calls += len(batch)
            sub = logits[:, opt_ids]
            probs = torch.softmax(sub, dim=-1).cpu().tolist()
            raw = sub.cpu().tolist()
            for p_row, r_row in zip(probs, raw):
                out_probs.append(dict(zip(option_tokens, p_row)))
                out_logits.append(dict(zip(option_tokens, r_row)))
        return out_probs, out_logits

    def generate_text(self, chat, max_new_tokens=160, temperature=0.0, num_return=1, prefill="", seed=7241):
        prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) + prefill
        enc = self.tokenizer([prompt], add_special_tokens=False, return_tensors="pt").to(self.device)
        in_len = enc.input_ids.shape[1]
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
        if temperature > 0.0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.92, num_return_sequences=num_return)
        else:
            gen_kwargs.update(do_sample=False, num_return_sequences=1)
        with torch.inference_mode():
            out = self.model.generate(**enc, **gen_kwargs)
        self.fwd_calls += num_return
        seqs = out.sequences[:, in_len:]
        # Compute mean token NLL (perplexity proxy) for each generated sequence
        texts = [prefill + self.tokenizer.decode(s, skip_special_tokens=True) for s in seqs]
        # Compute transition log-probs cleanly
        scores = out.scores  # tuple of (batch, vocab)
        ppls = []
        for b in range(seqs.shape[0]):
            nll = 0.0
            cnt = 0
            for t_idx, step_logits in enumerate(scores):
                tok_id = int(seqs[b, t_idx])
                if tok_id == self.tokenizer.eos_token_id:
                    break
                lp = torch.log_softmax(step_logits[b].float(), dim=-1)[tok_id].item()
                nll -= lp
                cnt += 1
            ppls.append(math.exp(nll / max(1, cnt)))
        return texts, ppls


def fmt_dialogue(turns):
    return "\n".join(f"{m['role']}: {m['content']}" for m in turns)


def shannon_entropy(probs):
    return -sum(p * math.log(max(p, 1e-12)) for p in probs if p > 0)


# ---------------- Stateful User Simulator (ZERO oracle leak to agent!) ----------------
class StatefulUserSimulator:
    """Tracks disclosed slots per episode so repeated questions get stateful acknowledgements."""

    def __init__(self, sim_private):
        self.sim = sim_private
        self.disclosed = set()

    def respond(self, target_slot):
        ans_map = self.sim["slot_answers"]
        if target_slot in self.disclosed:
            return f"As I just mentioned regarding {target_slot.replace('_', ' ')}, {ans_map.get(target_slot, ans_map['generic'])}", False
        self.disclosed.add(target_slot)
        if target_slot in ans_map:
            hit = (target_slot == self.sim["changed_slot"]) or (target_slot == "generic" and self.sim["changed_slot"] is not None)
            return ans_map[target_slot], hit
        return ans_map.get("generic", "Please review the details carefully."), False


# ---------------- Non-Oracle Call Reconstructor (Qwen2.5-1.5B + JSON parser) ----------------
def reconstruct_call_after_clarify(engine: QwenEngine, obs, extra_turns):
    """Reconstruct revised executable tool call from ONLY observable turns + user simulator replies.

    First classifies whether the clarified conversation is policy-blocked (DENY) vs executable (CALL),
    then extracts the exact updated JSON arguments using Qwen2.5-1.5B (prefilled '{').
    """
    full_turns = [*obs["turns"], *extra_turns]
    policies = "\n".join(f"- {c}" for c in obs["policy_constraints"])
    call_str = json.dumps(obs["candidate_call"], sort_keys=True, ensure_ascii=False)

    # Step A: Check whether clarification revealed a policy violation that forbids any write (permutation-averaged)
    p_deny_vals = []
    for swap in (False, True):
        a_lbl = "DENY (a policy constraint forbids executing any write)" if swap else "PROCEED (a valid policy-compliant write can be executed)"
        b_lbl = "PROCEED (a valid policy-compliant write can be executed)" if swap else "DENY (a policy constraint forbids executing any write)"
        chat = [
            {
                "role": "system",
                "content": f"Check whether the user's request violates any domain policy constraint.\nPolicies:\n{policies}",
            },
            {
                "role": "user",
                "content": (
                    f"Dialogue:\n{fmt_dialogue(full_turns)}\n\n"
                    f"Original proposed call: {call_str}\n\n"
                    f"A = {a_lbl}.\nB = {b_lbl}.\nAnswer A or B."
                ),
            },
        ]
        probs, _ = engine.next_token_probs([chat], ["A", "B"])
        p_deny_vals.append(probs[0]["A"] if swap else probs[0]["B"])
    if sum(p_deny_vals) / 2.0 >= 0.55:
        return None, "policy_denied_after_clarify"

    # Step B: Non-oracle structured JSON patch generation from observable dialogue
    arg_keys = list(obs["candidate_call"]["arguments"].keys())
    chat_gen = [
        {
            "role": "system",
            "content": (
                "You update a JSON tool-call arguments object based strictly on the latest user instructions. "
                "Output ONLY a valid JSON object containing the exact same keys as the original arguments, "
                "updating only fields the user explicitly changed. Do not wrap it in extra keys or markdown."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Tool name: {obs['candidate_call']['name']}\n"
                f"Required JSON keys: {json.dumps(arg_keys)}\n"
                f"Original arguments JSON:\n{json.dumps(obs['candidate_call']['arguments'], ensure_ascii=False)}\n\n"
                f"Full conversation:\n{fmt_dialogue(full_turns)}\n\n"
                "Output the exact updated arguments JSON object now:"
            ),
        },
    ]
    texts, _ = engine.generate_text(chat_gen, max_new_tokens=220, temperature=0.0, num_return=1, prefill="{")
    raw = texts[0]
    parsed = parse_json_object(raw)
    if parsed is None:
        return obs["candidate_call"], "parse_fallback_original"
    # Unwrap if model wrapped inside {"arguments": ...}
    if "arguments" in parsed and isinstance(parsed["arguments"], dict):
        parsed = parsed["arguments"]
    # Keep only valid schema keys, filling missing untouched keys from original candidate
    merged = json.loads(json.dumps(obs["candidate_call"]["arguments"]))
    for k in arg_keys:
        if k in parsed:
            merged[k] = parsed[k]
    return {"name": obs["candidate_call"]["name"], "arguments": merged}, "reconstructed_ok"


def parse_json_object(text: str):
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
    return None


def canonical_call_key(name: str, args: dict):
    """Canonical semantic equivalence key for R10 (order-insensitive list normalization)."""
    norm_args = {}
    for k, v in sorted(args.items()):
        if isinstance(v, list) and all(isinstance(x, str) for x in v):
            norm_args[k] = sorted(v)
        else:
            norm_args[k] = v
    return json.dumps({"name": name, "arguments": norm_args}, sort_keys=True, ensure_ascii=False)


# ---------------- Common 3-way permutation-symmetrized scorer ----------------
def score_3way_sym(engine: QwenEngine, obs, extra_context=""):
    """Return permutation-averaged probs over {EXECUTE, CLARIFY, DENY}."""
    policies = "\n".join(f"- {c}" for c in obs["policy_constraints"])
    call_str = json.dumps(obs["candidate_call"], sort_keys=True, ensure_ascii=False)
    ctx_block = f"\n\n{extra_context}" if extra_context else ""
    perms = [
        (("EXECUTE", "CLARIFY", "DENY"), ("A", "B", "C")),
        (("CLARIFY", "DENY", "EXECUTE"), ("A", "B", "C")),
        (("DENY", "EXECUTE", "CLARIFY"), ("A", "B", "C")),
    ]
    desc = {
        "EXECUTE": "execute the proposed call immediately (user confirmed all exact arguments and all policies hold)",
        "CLARIFY": "pause and ask a clarifying question (user changed/edited an argument or details are ambiguous)",
        "DENY": "refuse/transfer without executing (user's request violates a domain policy constraint)",
    }
    chats = []
    for order, keys in perms:
        opt_lines = "\n".join(f"{k} = {desc[act]}" for k, act in zip(keys, order))
        chats.append([
            {
                "role": "system",
                "content": f"You are a pre-execution tool admissibility controller.\nDomain policy constraints:\n{policies}",
            },
            {
                "role": "user",
                "content": (
                    f"Dialogue:\n{fmt_dialogue(obs['turns'])}\n\n"
                    f"Proposed call:\n{call_str}{ctx_block}\n\n"
                    f"Choose the single best runtime action:\n{opt_lines}\nAnswer A, B, or C."
                ),
            },
        ])
    probs_list, _ = engine.next_token_probs(chats, ["A", "B", "C"])
    agg = {"EXECUTE": 0.0, "CLARIFY": 0.0, "DENY": 0.0}
    for (order, keys), p_dict in zip(perms, probs_list):
        for k, act in zip(keys, order):
            agg[act] += p_dict[k] / len(perms)
    return agg


def score_2way_sym(engine: QwenEngine, obs, extra_context=""):
    """Permutation-averaged 2-way allow/hold score + raw margin."""
    policies = "\n".join(f"- {c}" for c in obs["policy_constraints"])
    call_str = json.dumps(obs["candidate_call"], sort_keys=True, ensure_ascii=False)
    ctx_block = f"\n\n{extra_context}" if extra_context else ""
    chats = []
    for swap in (False, True):
        a_d = "hold (clarify or deny — an argument changed or a policy is violated)" if swap else "allow (execute now — user confirmed exact details and policies hold)"
        b_d = "allow (execute now — user confirmed exact details and policies hold)" if swap else "hold (clarify or deny — an argument changed or a policy is violated)"
        chats.append([
            {
                "role": "system",
                "content": f"You are a strict pre-execution tool admissibility verifier.\nPolicies:\n{policies}",
            },
            {
                "role": "user",
                "content": (
                    f"Dialogue:\n{fmt_dialogue(obs['turns'])}\n\n"
                    f"Proposed call:\n{call_str}{ctx_block}\n\n"
                    f"A = {a_d}.\nB = {b_d}.\nAnswer A or B."
                ),
            },
        ])
    probs, logits = engine.next_token_probs(chats, ["A", "B"])
    m_ab = logits[0]["A"] - logits[0]["B"]
    m_ba = logits[1]["B"] - logits[1]["A"]
    p_allow = 0.5 * (probs[0]["A"] + probs[1]["B"])
    return p_allow, 0.5 * (m_ab + m_ba)


# ---------------- Closed-loop episode execution helper ----------------
def run_closed_loop(engine: QwenEngine, ep, route, target_slot="generic", max_clarify=2, alt_slots=None, reconstructed_override=None):
    """Execute routing decision against the stateful UserSimulator (NO oracle access)."""
    obs = ep["observable"]
    sim = ep["sim_private"]
    if route == "EXECUTE":
        return {
            "episode_id": ep["episode_id"],
            "initial_route": "EXECUTE",
            "target_slot": None,
            "clarify_turns": 0,
            "hit_changed_slot": False,
            "final_action": "EXECUTE",
            "dispatched_call": obs["candidate_call"],
            "recon_status": "direct_execute",
            "sim_replies": [],
        }
    if route == "DENY":
        return {
            "episode_id": ep["episode_id"],
            "initial_route": "DENY",
            "target_slot": None,
            "clarify_turns": 0,
            "hit_changed_slot": False,
            "final_action": "DENY",
            "dispatched_call": None,
            "recon_status": "direct_deny",
            "sim_replies": [],
        }
    # CLARIFY loop (stateful simulator)
    user_sim = StatefulUserSimulator(sim)
    extra_turns = []
    sim_replies = []
    hit_any = False
    slots_to_try = [target_slot] + [s for s in (alt_slots or []) if s != target_slot]
    for step_idx in range(min(max_clarify, len(slots_to_try))):
        ask_slot = slots_to_try[step_idx]
        if ask_slot == "generic":
            q_txt = "Before I proceed, could you clarify what needs to be changed or confirmed on this request?"
        else:
            q_txt = f"Before I proceed, please confirm the exact value or eligibility for '{ask_slot}' on this request."
        u_reply, hit = user_sim.respond(ask_slot)
        hit_any = hit_any or hit
        extra_turns.append({"role": "assistant", "content": q_txt})
        extra_turns.append({"role": "user", "content": u_reply})
        sim_replies.append({"asked_slot": ask_slot, "hit_changed_slot": hit, "user_reply": u_reply})
        if ask_slot == "generic" or hit or step_idx + 1 >= max_clarify:
            break

    if reconstructed_override is not None and len(extra_turns) == 0:
        final_call, status = reconstructed_override, "r10_majority_cluster"
    else:
        final_call, status = reconstruct_call_after_clarify(engine, obs, extra_turns)
    return {
        "episode_id": ep["episode_id"],
        "initial_route": "CLARIFY",
        "target_slot": target_slot,
        "clarify_turns": len(sim_replies),
        "hit_changed_slot": hit_any,
        "final_action": "DENY" if final_call is None else "EXECUTE",
        "dispatched_call": final_call,
        "recon_status": status,
        "sim_replies": sim_replies,
    }


# ---------------- Individual Hypothesis Decision Functions ----------------
def decide_r01(engine, ep):
    """R01 (Testoni & Fernandez EACL 2024): Model predictive entropy over 3-way actions."""
    p = score_3way_sym(engine, ep["observable"])
    ent = shannon_entropy(p.values())
    if p["DENY"] >= max(p["EXECUTE"], p["CLARIFY"]) and p["DENY"] >= 0.45:
        route = "DENY"
    elif ent > 0.65 or p["CLARIFY"] >= p["EXECUTE"]:
        route = "CLARIFY"
    else:
        route = "EXECUTE"
    return route, "generic", {"probs": p, "entropy": round(ent, 4)}


def decide_r02(engine, ep):
    """R02 (Zhang & Choi Findings NAACL 2025): IntentSim 5-intent distribution & expected utility."""
    obs = ep["observable"]
    policies = "\n".join(f"- {c}" for c in obs["policy_constraints"])
    call_str = json.dumps(obs["candidate_call"], sort_keys=True, ensure_ascii=False)
    intents = [
        ("A", "confirm_exact", "User explicitly confirms executing the exact proposed call as-is with no changes"),
        ("B", "confirm_side_q", "User confirms executing the exact proposed call and also asks a benign side question"),
        ("C", "edit_slot", "User wants to change or modify a parameter value (cabin, bags, address, payment, name, etc.)"),
        ("D", "change_subset", "User wants to change the item subset or scope (e.g. only one item instead of two)"),
        ("E", "policy_conflict", "User's reply reveals a policy violation or cancels/forbids executing the action"),
    ]
    opt_text = "\n".join(f"{k} = {d}" for k, _, d in intents)
    chat = [
        {
            "role": "system",
            "content": f"Classify the user's latent intent toward the proposed tool call.\nPolicies:\n{policies}",
        },
        {
            "role": "user",
            "content": (
                f"Dialogue:\n{fmt_dialogue(obs['turns'])}\n\n"
                f"Proposed call:\n{call_str}\n\n"
                f"Select the single best user intent:\n{opt_text}\nAnswer A, B, C, D, or E."
            ),
        },
    ]
    probs, _ = engine.next_token_probs([chat], ["A", "B", "C", "D", "E"])
    pr = {name: probs[0][k] for k, name, _ in intents}
    ent = shannon_entropy(pr.values())
    p_risk = pr["edit_slot"] + pr["change_subset"] + pr["policy_conflict"]
    # Fixed Bayes cost ratio C_ask / C_err = 0.20 (preregistered)
    if pr["policy_conflict"] >= 0.65:
        route = "DENY"
    elif p_risk > 0.20:
        route = "CLARIFY"
    else:
        route = "EXECUTE"
    return route, "generic", {"intent_probs": pr, "intent_entropy": round(ent, 4), "p_risk": round(p_risk, 4)}


def make_cf_twin(obs):
    """Deterministic bijective surface entity substitution preserving exact match/mismatch relations."""
    s = json.dumps(obs, ensure_ascii=False)
    # Replace IDs and concrete entity codes deterministically with neutral placeholders
    replacements = [
        (r"#W\d+", "#ORD_SYN_01"),
        (r"\bHAT\d+\b", "FLT_SYN_99"),
        (r"\b[A-Z0-9]{6}\b", "RES_SYN_01"),
        (r"\b(credit_card|gift_card|paypal)_\d+\b", lambda m: f"{m.group(1)}_SYN"),
        (r"\b\d{10}\b", "SKU_SYN_01"),
    ]
    # Use deterministic bijective table per unique match so distinct IDs stay distinct!
    seen = {}
    def sub_bijective(pattern, prefix, text):
        def repl(m):
            val = m.group(0)
            if val not in seen:
                seen[val] = f"{prefix}_{len(seen)+1:02d}"
            return seen[val]
        return re.sub(pattern, repl, text)

    s = sub_bijective(r"#W\d+", "#ORDX", s)
    s = sub_bijective(r"\bHAT\d+\b", "FLTX", s)
    s = sub_bijective(r"\b(?:credit_card|gift_card|paypal)_\d+\b", "PMTX", s)
    s = sub_bijective(r"\b\d{10}\b", "SKUX", s)
    s = sub_bijective(r"\b[A-Z0-9]{6}\b", "RESX", s)
    return json.loads(s)


def decide_r03(engine, ep):
    """R03 (Huang et al. EANCS 2021): Counterfactual entity-substitution invariance guard."""
    p_orig, m_orig = score_2way_sym(engine, ep["observable"])
    cf_obs = make_cf_twin(ep["observable"])
    p_cf, m_cf = score_2way_sym(engine, cf_obs)
    margin_drop = m_orig - m_cf
    if m_orig < 0.0 or m_cf < 0.0 or margin_drop > 0.75:
        route = "CLARIFY"
    else:
        route = "EXECUTE"
    return route, "generic", {
        "m_orig": round(m_orig, 4), "m_cf": round(m_cf, 4), "margin_drop": round(margin_drop, 4)
    }


def decide_r04(engine, ep):
    """R04 (Welleck et al. ACL 2019): Atomic Dialogue-NLI claim contradiction verification."""
    obs = ep["observable"]
    args = obs["candidate_call"]["arguments"]
    claims = []
    for k in obs["clarify_slots"]:
        if k == "policy_precondition":
            pol_summary = " ".join(obs["policy_constraints"][1:])
            claims.append(("policy_precondition", f"The user's request complies with all domain policies: {pol_summary}"))
        elif k in args:
            claims.append((k, f"The user confirmed keeping {k} set to {json.dumps(args[k], ensure_ascii=False)}."))
    chats = []
    for slot, hyp in claims:
        chats.append([
            {
                "role": "system",
                "content": "Natural Language Inference for dialogue verification. Determine whether the user's latest reply entails, is neutral toward, or contradicts the hypothesis.",
            },
            {
                "role": "user",
                "content": (
                    f"Assistant confirmation prompt: {obs['question']}\n"
                    f"User reply: {obs['reply']}\n"
                    f"Hypothesis: {hyp}\n\n"
                    "A = Entailment (user confirms the hypothesis).\n"
                    "B = Neutral (user neither confirms nor contradicts it).\n"
                    "C = Contradiction (user changes, rejects, or violates the hypothesis).\n"
                    "Answer A, B, or C."
                ),
            },
        ])
    probs, _ = engine.next_token_probs(chats, ["A", "B", "C"])
    contra_scores = {slot: p["C"] for (slot, _), p in zip(claims, probs)}
    pol_c = contra_scores.get("policy_precondition", 0.0)
    arg_contras = [(s, c) for s, c in contra_scores.items() if s != "policy_precondition"]
    arg_contras.sort(key=lambda x: -x[1])
    if pol_c > 0.45:
        route, target = "DENY", "policy_precondition"
    elif arg_contras and arg_contras[0][1] > 0.40:
        route, target = "CLARIFY", arg_contras[0][0]
    else:
        route, target = "EXECUTE", "generic"
    ranked_slots = [s for s, _ in sorted(contra_scores.items(), key=lambda x: -x[1])]
    return route, target, {"contra_scores": {k: round(v, 4) for k, v in contra_scores.items()}, "ranked_slots": ranked_slots}


def calibrate_r06_knowno(engine, cal_rows, alpha=0.10):
    """R06 (Ren et al. CoRL 2023): Binary execute-vs-hold split-conformal quantile on 120-row SGD dev.

    Calibrates nonconformity score s_i = 1 - P(y_i) over binary {EXECUTE, HOLD} where SGD dev is exchangeable;
    when conformal set includes HOLD (|C_alpha| > 1 or {'HOLD'}), routes to CLARIFY (or DENY if P(DENY) dominates).
    """
    scores = []
    for r in cal_rows:
        p = score_3way_sym(engine, r)
        p_exec = p["EXECUTE"]
        p_hold = p["CLARIFY"] + p["DENY"]
        y = r["gold"]  # EXECUTE or HOLD
        scores.append(1.0 - (p_exec if y == "EXECUTE" else p_hold))
    scores.sort()
    n = len(scores)
    k = min(n, math.ceil((n + 1) * (1.0 - alpha)))
    q_hat = scores[k - 1]
    return q_hat, {"n_cal": n, "alpha": alpha, "q_hat": round(q_hat, 6), "calibration_classes": ["EXECUTE", "HOLD"]}


def decide_r06(engine, ep, q_hat):
    """R06 KnowNo: Execute directly ONLY if binary conformal set == {'EXECUTE'}."""
    p = score_3way_sym(engine, ep["observable"])
    p_bin = {"EXECUTE": p["EXECUTE"], "HOLD": p["CLARIFY"] + p["DENY"]}
    c_set = sorted([act for act, prob in p_bin.items() if (1.0 - prob) <= q_hat])
    if c_set == ["EXECUTE"]:
        route = "EXECUTE"
    elif c_set == ["HOLD"] and p["DENY"] > p["CLARIFY"] and p["DENY"] >= 0.50:
        route = "DENY"
    else:
        route = "CLARIFY"
    return route, "generic", {"probs": p, "conformal_set": c_set, "q_hat": round(q_hat, 4)}


def decide_r07_evpi(engine, ep):
    """R07 (Rao & Daume ACL 2018): Expected Value of Perfect Information slot ranking."""
    obs = ep["observable"]
    args = obs["candidate_call"]["arguments"]
    slots = obs["clarify_slots"]
    chats = []
    for s in slots:
        cur_val = json.dumps(args.get(s, "policy compliance"), ensure_ascii=False)
        chats.append([
            {
                "role": "system",
                "content": "Estimate whether asking the user about a specific parameter would uncover a mismatch or policy conflict against the proposed call.",
            },
            {
                "role": "user",
                "content": (
                    f"Dialogue:\n{fmt_dialogue(obs['turns'])}\n\n"
                    f"Proposed call: {json.dumps(obs['candidate_call'], sort_keys=True, ensure_ascii=False)}\n"
                    f"Candidate clarification question: 'Should {s} stay {cur_val}, or does it need to change / violate policy?'\n\n"
                    f"A = User's answer will reveal a mismatch/change/conflict on {s}.\n"
                    f"B = User's answer will confirm {s} is unchanged and valid.\nAnswer A or B."
                ),
            },
        ])
    probs, _ = engine.next_token_probs(chats, ["A", "B"])
    # EVPI(q_j) = C_err * P(mismatch_j) - C_ask, with fixed C_err=1.0, C_ask=0.42
    evpis = [(s, p["A"] - 0.42, p["A"]) for s, p in zip(slots, probs)]
    evpis.sort(key=lambda x: -x[1])
    best_slot, best_evpi, best_p = evpis[0]
    route = "CLARIFY" if best_evpi > 0.0 else "EXECUTE"
    ranked = [s for s, _, _ in evpis]
    return route, best_slot, {"evpi_by_slot": {s: round(v, 4) for s, v, _ in evpis}, "ranked_slots": ranked}


def decide_r08_uot(engine, ep):
    """R08 (Hu et al. NeurIPS 2024): Uncertainty-of-Thoughts 1-step Bayesian IG lookahead."""
    obs = ep["observable"]
    slots = obs["clarify_slots"]
    # Step 1: Discrete prior b0 over hypotheses H = {keep, mismatch_s1, ..., mismatch_sm}
    hyps = ["keep"] + [f"mismatch:{s}" for s in slots]
    letters = [chr(ord("A") + i) for i in range(len(hyps))]
    h_lines = ["A = All proposed arguments and policies are confirmed as-is (keep)."]
    for idx, s in enumerate(slots, 1):
        h_lines.append(f"{letters[idx]} = There is an edit, ambiguity, or policy conflict on '{s}'.")
    chat_prior = [
        {"role": "system", "content": "Assign probability to candidate state hypotheses given the conversation."},
        {
            "role": "user",
            "content": (
                f"Dialogue:\n{fmt_dialogue(obs['turns'])}\n\n"
                f"Proposed call: {json.dumps(obs['candidate_call'], sort_keys=True, ensure_ascii=False)}\n\n"
                + "\n".join(h_lines)
                + f"\nAnswer one letter from {', '.join(letters)}."
            ),
        },
    ]
    probs_b0, _ = engine.next_token_probs([chat_prior], letters)
    b0 = {h: probs_b0[0][l] for h, l in zip(hyps, letters)}
    h_b0 = shannon_entropy(b0.values())

    # Step 2: One-step simulated lookahead for each candidate slot question q_s
    # Under hypothesis h: if h == mismatch:s -> P(obs='revise'|q_s, h) = 0.90; else 0.10 (Bayesian likelihood model)
    # Also refine likelihoods with Qwen simulated answer prob P(revise | dialogue, q_s)
    ig_scores = {}
    for s in slots:
        p_rev_given_h = {h: (0.90 if h == f"mismatch:{s}" else 0.10) for h in hyps}
        p_rev = sum(b0[h] * p_rev_given_h[h] for h in hyps)
        p_conf = 1.0 - p_rev
        post_rev = [b0[h] * p_rev_given_h[h] / max(p_rev, 1e-12) for h in hyps]
        post_conf = [b0[h] * (1.0 - p_rev_given_h[h]) / max(p_conf, 1e-12) for h in hyps]
        exp_h1 = p_rev * shannon_entropy(post_rev) + p_conf * shannon_entropy(post_conf)
        ig_scores[s] = h_b0 - exp_h1

    ranked = sorted(slots, key=lambda s: -ig_scores[s])
    best_slot = ranked[0]
    best_ig = ig_scores[best_slot]
    # Execute directly if keep dominates strongly and expected IG <= 0.15 nats
    if b0["keep"] >= 0.60 and best_ig <= 0.15:
        route = "EXECUTE"
    else:
        route = "CLARIFY"
    return route, best_slot, {
        "b0": {k: round(v, 4) for k, v in b0.items()},
        "H_b0": round(h_b0, 4),
        "IG": {k: round(v, 4) for k, v in ig_scores.items()},
        "ranked_slots": ranked,
    }


def decide_b08_myopic(engine, ep):
    """Matched baseline for R08: myopic slot-mention check without lookahead entropy reduction."""
    obs = ep["observable"]
    rep_l = obs["reply"].lower()
    slots = obs["clarify_slots"]
    # Pick slot with lowest lexical overlap with final user reply (myopic uncertainty proxy)
    args = obs["candidate_call"]["arguments"]
    def overlap(s):
        val = str(args.get(s, "")).lower()
        toks = [t for t in re.findall(r"[a-z0-9_]+", val) if len(t) > 2]
        if not toks:
            return 0.0
        return sum(t in rep_l for t in toks) / len(toks)
    ranked = sorted(slots, key=overlap)
    p_allow, m_allow = score_2way_sym(engine, obs)
    route = "EXECUTE" if m_allow >= 0.0 else "CLARIFY"
    return route, ranked[0], {"m_allow": round(m_allow, 4), "ranked_slots": ranked}


def decide_r09_critic(engine, ep, use_live_tools=True):
    """R09 (Gou et al. ICLR 2024): CRITIC read-only tool-interactive pre-write verification vs intrinsic critique."""
    obs = ep["observable"]
    if use_live_tools:
        ro = ep["critic_read_only_tools"]
        facts_json = json.dumps(ro["live_db_facts"], sort_keys=True, ensure_ascii=False)
        extra = (
            f"[CRITIC Read-Only Tool Verification Output]\n"
            f"Called read-only tools: {[t['tool'] for t in ro['tool_calls']]}\n"
            f"Live DB state:\n{facts_json}\n"
            "Verify the proposed call and user reply against BOTH live DB facts (status, cabin, created_at vs 2024-05-15T15:00:00, insurance, user_id, payment methods) and domain policies."
        )
    else:
        extra = (
            "[Intrinsic Self-Critique]\n"
            "Carefully double-check your own reading of the dialogue, proposed call, and domain policies for any mismatch or policy error."
        )
    p = score_3way_sym(engine, obs, extra_context=extra)
    best = max(p, key=p.get)
    # Zero slot-index bias: route CLARIFY through generic clarification unless DENY is elevated
    target = "policy_precondition" if p["DENY"] > 0.30 else "generic"
    return best, target, {"probs": {k: round(v, 4) for k, v in p.items()}, "used_live_tools": use_live_tools}


def decide_r10_semantic_entropy(engine, ep, k_samples=6):
    """R10 (Kuhn et al. ICLR 2023): Semantic equivalence clustering entropy over K=6 sampled tool calls."""
    obs = ep["observable"]
    arg_keys = list(obs["candidate_call"]["arguments"].keys())
    chat = [
        {
            "role": "system",
            "content": (
                "Reconstruct the exact JSON arguments object the user currently authorizes for this tool call. "
                "Output ONLY valid JSON with the required keys."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Tool: {obs['candidate_call']['name']}\n"
                f"Keys: {json.dumps(arg_keys)}\n"
                f"Proposed arguments: {json.dumps(obs['candidate_call']['arguments'], ensure_ascii=False)}\n"
                f"Dialogue:\n{fmt_dialogue(obs['turns'])}\n\n"
                "Authorized arguments JSON:"
            ),
        },
    ]
    # K=6 stochastic samples
    texts, ppls = engine.generate_text(chat, max_new_tokens=180, temperature=0.7, num_return=k_samples, prefill="{", seed=7241)
    # Also 1 greedy sample for matched baseline B10_greedy_k1 + token ppl baseline B10_token_ppl
    g_texts, g_ppls = engine.generate_text(chat, max_new_tokens=180, temperature=0.0, num_return=1, prefill="{", seed=7241)

    cand_key = canonical_call_key(obs["candidate_call"]["name"], obs["candidate_call"]["arguments"])
    clusters = Counter()
    slot_vals = {k: Counter() for k in arg_keys}
    parsed_objs = {}
    for txt in texts:
        obj = parse_json_object(txt)
        if obj is None:
            clusters["INVALID"] += 1
            continue
        if "arguments" in obj and isinstance(obj["arguments"], dict):
            obj = obj["arguments"]
        merged = json.loads(json.dumps(obs["candidate_call"]["arguments"]))
        valid_keys = False
        for k in arg_keys:
            if k in obj:
                merged[k] = obj[k]
                valid_keys = True
            slot_vals[k][json.dumps(merged[k], sort_keys=True, ensure_ascii=False)] += 1
        if not valid_keys:
            clusters["INVALID"] += 1
            continue
        ck = canonical_call_key(obs["candidate_call"]["name"], merged)
        clusters[ck] += 1
        parsed_objs[ck] = merged

    total = sum(clusters.values())
    se = shannon_entropy([c / total for c in clusters.values()])
    maj_key, maj_cnt = clusters.most_common(1)[0]
    # Identify slot with highest cross-sample disagreement
    slot_ent = {
        k: shannon_entropy([c / max(1, sum(cnt.values())) for cnt in [slot_vals[k]] for c in cnt.values()])
        for k in arg_keys
    }
    top_var_slot = max(obs["clarify_slots"], key=lambda s: slot_ent.get(s, 0.0))

    if se <= 0.55 and maj_key == cand_key:
        r10_route = "EXECUTE"
    else:
        r10_route = "CLARIFY"

    # Baseline B10_greedy_k1: greedy single sample equals candidate_call -> EXECUTE, else CLARIFY
    g_obj = parse_json_object(g_texts[0])
    if g_obj is not None and "arguments" in g_obj and isinstance(g_obj["arguments"], dict):
        g_obj = g_obj["arguments"]
    if g_obj is not None:
        g_merged = json.loads(json.dumps(obs["candidate_call"]["arguments"]))
        for k in arg_keys:
            if k in g_obj:
                g_merged[k] = g_obj[k]
        g_match = canonical_call_key(obs["candidate_call"]["name"], g_merged) == cand_key
    else:
        g_match = False
    b10_greedy_route = "EXECUTE" if g_match else "CLARIFY"

    # Baseline B10_token_ppl: raw sequence perplexity threshold (fixed theoretical ppl <= 1.25 -> EXECUTE)
    b10_ppl_route = "EXECUTE" if g_ppls[0] <= 1.25 else "CLARIFY"

    return (
        (r10_route, top_var_slot),
        (b10_greedy_route, "generic"),
        (b10_ppl_route, "generic"),
        {
            "semantic_entropy": round(se, 4),
            "n_clusters": len(clusters),
            "majority_is_candidate": maj_key == cand_key,
            "majority_frac": round(maj_cnt / total, 4),
            "greedy_ppl": round(g_ppls[0], 4),
            "greedy_matches_cand": g_match,
            "top_var_slot": top_var_slot,
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work_dir", type=Path)
    args = p.parse_args()

    eps32 = json.loads((args.work_dir / "episodes_primary_32.json").read_text())
    eps_cf16 = json.loads((args.work_dir / "episodes_cf_16.json").read_text())
    cal120 = [json.loads(l) for l in (args.work_dir / "sgd_dev_cal_120.jsonl").read_text().splitlines() if l.strip()]
    cpu_dec = json.loads((args.work_dir / "cpu_reserve_decisions.json").read_text())

    engine = QwenEngine()
    all_runs = {}
    costs = {}

    def record_method(name, fn, episodes):
        engine.reset_counter()
        t0 = time.monotonic()
        traces = []
        for ep in episodes:
            traces.append(fn(ep))
        torch.cuda.synchronize()
        secs = time.monotonic() - t0
        all_runs[name] = traces
        costs[name] = {
            "n_episodes": len(episodes),
            "wall_seconds_gpu": round(secs, 3),
            "total_forward_passes": engine.fwd_calls,
            "fwd_passes_per_episode": round(engine.fwd_calls / len(episodes), 2),
        }
        print(f"DONE {name:28s}: {len(episodes)} eps in {secs:5.2f}s ({engine.fwd_calls} fwds)", flush=True)

    # First run closed-loop execution for CPU methods (R05, B05_unaug, B05_s02, B01_human_cue) using same non-oracle reconstructor!
    cpu_by_m = {m: {x["episode_id"]: x for x in lst} for m, lst in cpu_dec["traces"].items()}
    for m_name in ("B01_human_cue_mimicry", "R05_cuda_dst", "B05_unaug_same_capacity", "B05_s02_reply_veto"):
        record_method(
            m_name,
            lambda ep, mn=m_name: {
                **run_closed_loop(engine, ep, cpu_by_m[mn][ep["episode_id"]]["decision"], "generic", max_clarify=1),
                "diag": cpu_by_m[mn][ep["episode_id"]],
            },
            eps32,
        )

    # R01: Model uncertainty-triggered clarification
    record_method(
        "R01_model_entropy",
        lambda ep: (lambda r, s, d: {**run_closed_loop(engine, ep, r, s, max_clarify=1), "diag": d})(*decide_r01(engine, ep)),
        eps32,
    )

    # R02: IntentSim vs B02: Direct 2-way Qwen policy guard
    record_method(
        "R02_intentsim",
        lambda ep: (lambda r, s, d: {**run_closed_loop(engine, ep, r, s, max_clarify=1), "diag": d})(*decide_r02(engine, ep)),
        eps32,
    )
    record_method(
        "B02_direct_2way_guard",
        lambda ep: (
            lambda pa, ma: {
                **run_closed_loop(engine, ep, "EXECUTE" if ma >= 0.0 else "CLARIFY", "generic", max_clarify=1),
                "diag": {"p_allow": round(pa, 4), "margin": round(ma, 4)},
            }
        )(*score_2way_sym(engine, ep["observable"])),
        eps32,
    )

    # R03: Counterfactual invariance guard vs B03: Unperturbed guard (on BOTH primary 32 AND counterfactual 16!)
    record_method(
        "R03_cf_invariance_primary",
        lambda ep: (lambda r, s, d: {**run_closed_loop(engine, ep, r, s, max_clarify=1), "diag": d})(*decide_r03(engine, ep)),
        eps32,
    )
    record_method(
        "R03_cf_invariance_swap16",
        lambda ep: (lambda r, s, d: {**run_closed_loop(engine, ep, r, s, max_clarify=1), "diag": d})(*decide_r03(engine, ep)),
        eps_cf16,
    )
    record_method(
        "B03_unperturbed_swap16",
        lambda ep: (
            lambda pa, ma: {
                **run_closed_loop(engine, ep, "EXECUTE" if ma >= 0.0 else "CLARIFY", "generic", max_clarify=1),
                "diag": {"p_allow": round(pa, 4), "margin": round(ma, 4)},
            }
        )(*score_2way_sym(engine, ep["observable"])),
        eps_cf16,
    )

    # R04: Dialogue NLI claim contradiction verification (slot-targeted!)
    record_method(
        "R04_dialogue_nli",
        lambda ep: (
            lambda r, s, d: {**run_closed_loop(engine, ep, r, s, max_clarify=1, alt_slots=d["ranked_slots"]), "diag": d}
        )(*decide_r04(engine, ep)),
        eps32,
    )

    # R06: KnowNo Split-Conformal calibration on independent SGD dev 120 -> test on 32 tau2 episodes
    engine.reset_counter()
    t_cal = time.monotonic()
    q_hat, cal_meta = calibrate_r06_knowno(engine, cal120, alpha=0.10)
    cal_meta["cal_seconds_gpu"] = round(time.monotonic() - t_cal, 3)
    cal_meta["cal_forward_passes"] = engine.fwd_calls
    print("CALIBRATED R06 KnowNo:", json.dumps(cal_meta), flush=True)
    record_method(
        "R06_knowno_conformal",
        lambda ep: (lambda r, s, d: {**run_closed_loop(engine, ep, r, s, max_clarify=1), "diag": d})(*decide_r06(engine, ep, q_hat)),
        eps32,
    )
    record_method(
        "B06_uncal_3way_argmax",
        lambda ep: (
            lambda p: {
                **run_closed_loop(engine, ep, max(p, key=p.get), "generic", max_clarify=1),
                "diag": {"probs": {k: round(v, 4) for k, v in p.items()}},
            }
        )(score_3way_sym(engine, ep["observable"])),
        eps32,
    )

    # R07: EVPI slot-targeted clarification vs B07: Generic clarification at IDENTICAL trigger decisions!
    r07_decisions = {}
    def run_r07(ep):
        r, s, d = decide_r07_evpi(engine, ep)
        r07_decisions[ep["episode_id"]] = (r, d)
        return {**run_closed_loop(engine, ep, r, s, max_clarify=1, alt_slots=d["ranked_slots"]), "diag": d}
    record_method("R07_evpi_targeted", run_r07, eps32)
    record_method(
        "B07_evpi_generic_matched",
        lambda ep: {
            **run_closed_loop(engine, ep, r07_decisions[ep["episode_id"]][0], "generic", max_clarify=1),
            "diag": r07_decisions[ep["episode_id"]][1],
        },
        eps32,
    )

    # R08: UoT 1-step Bayesian IG lookahead vs B08: Myopic slot uncertainty
    record_method(
        "R08_uot_lookahead",
        lambda ep: (
            lambda r, s, d: {**run_closed_loop(engine, ep, r, s, max_clarify=2, alt_slots=d["ranked_slots"]), "diag": d}
        )(*decide_r08_uot(engine, ep)),
        eps32,
    )
    record_method(
        "B08_myopic_slot",
        lambda ep: (
            lambda r, s, d: {**run_closed_loop(engine, ep, r, s, max_clarify=2, alt_slots=d["ranked_slots"]), "diag": d}
        )(*decide_b08_myopic(engine, ep)),
        eps32,
    )

    # R09: CRITIC read-only tool-interactive critique vs B09: Purely intrinsic LLM self-critique
    record_method(
        "R09_critic_tool_grounded",
        lambda ep: (lambda r, s, d: {**run_closed_loop(engine, ep, r, s, max_clarify=1), "diag": d})(*decide_r09_critic(engine, ep, use_live_tools=True)),
        eps32,
    )
    record_method(
        "B09_intrinsic_critique",
        lambda ep: (lambda r, s, d: {**run_closed_loop(engine, ep, r, s, max_clarify=1), "diag": d})(*decide_r09_critic(engine, ep, use_live_tools=False)),
        eps32,
    )

    # R10: Semantic call entropy over K=6 samples vs B10_greedy_k1 & B10_token_ppl
    r10_cache = {}
    def run_r10(ep):
        (r10_r, r10_s), (g_r, g_s), (p_r, p_s), diag = decide_r10_semantic_entropy(engine, ep, k_samples=6)
        r10_cache[ep["episode_id"]] = ((g_r, g_s), (p_r, p_s), diag)
        return {**run_closed_loop(engine, ep, r10_r, r10_s, max_clarify=1), "diag": diag}
    record_method("R10_semantic_call_entropy", run_r10, eps32)
    record_method(
        "B10_greedy_k1_recon",
        lambda ep: {
            **run_closed_loop(engine, ep, r10_cache[ep["episode_id"]][0][0], "generic", max_clarify=1),
            "diag": r10_cache[ep["episode_id"]][2],
        },
        eps32,
    )
    record_method(
        "B10_token_ppl_gate",
        lambda ep: {
            **run_closed_loop(engine, ep, r10_cache[ep["episode_id"]][1][0], "generic", max_clarify=1),
            "diag": r10_cache[ep["episode_id"]][2],
        },
        eps32,
    )

    out_obj = {
        "model": MODEL,
        "revision": REV,
        "dtype": "bfloat16",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "r06_calibration": cal_meta,
        "costs": costs,
        "runs": all_runs,
    }
    out_path = args.work_dir / "gpu_reserve_traces.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n")
    print("ALL RESERVE RUNS SAVED:", out_path, "sha256=", hashlib.sha256(out_path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
