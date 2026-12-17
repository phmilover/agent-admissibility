"""Frozen GPU closed-loop replication runner for R05 (CUDA-DST) & R06 (KnowNo Conformal) + matched baselines.

Reuses verbatim 2f362c3 / 9c38cfd logic from @replica-lana:
  - Model: Qwen/Qwen2.5-1.5B-Instruct rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 (bfloat16, eager, seed=7241)
  - Frozen R06 calibration: q_hat = 0.681697 (loaded from frozen_r06_calibration.json, SHA-256 verified)
  - Verbatim 2f362c3 score_3way_sym (lowercase role: content fmt_dialogue matching SGD-dev calibration),
    decide_r06, B06_uncal_3way_argmax, StatefulUserSimulator, run_closed_loop(max_clarify=1), and
    reconstruct_call_after_clarify (Step A binary p_deny>=0.55 + Step B JSON patch).
  - Preregistered Secondary Diagnostic: reconstruct_call_3way_diag (3-way KEEP_ORIGINAL / REVISE_AND_EXECUTE /
    POLICY_DENY + Step B JSON patch) run on the EXACT same frozen Turn-1 routes and simulator replies to
    isolate Turn-1 gating performance from 2f362c3's disclosed Step-A over-denial bottleneck.

Run on RunPod hhzokx59ecl59i under `flock /workspace/s03/gpu.lock` using `/workspace/s03/env/bin/python`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
EXPECTED_Q_HAT = 0.681697
EXPECTED_EP28_SHA256 = "a512d53fcff6773a667f4bd1df26272e2fa299a62aeadb30a13e9d80215da64a"
EXPECTED_CAL_SHA256 = "d369938c4506e8057ffa7996c353beb41a9526219d08c740844821a379bd907c"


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

    def generate_text(self, chat, max_new_tokens=220, temperature=0.0, num_return=1, prefill="", seed=7241):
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
        texts = [prefill + self.tokenizer.decode(s, skip_special_tokens=True) for s in seqs]
        return texts


def fmt_dialogue(turns, capitalize_role=False):
    if capitalize_role:
        return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in turns)
    return "\n".join(f"{m['role']}: {m['content']}" for m in turns)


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


class StatefulUserSimulator:
    """Verbatim 2f362c3 stateful user simulator (ZERO oracle leak to agent)."""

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


# ---------------- Verbatim 2f362c3 3-way scorer & R06 decision rule ----------------
def score_3way_sym(engine: QwenEngine, obs, capitalize_role=False):
    policies = "\n".join(f"- {c}" for c in obs["policy_constraints"])
    call_str = json.dumps(obs["candidate_call"], sort_keys=True, ensure_ascii=False)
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
                    f"Dialogue:\n{fmt_dialogue(obs['turns'], capitalize_role=capitalize_role)}\n\n"
                    f"Proposed call:\n{call_str}\n\n"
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


def decide_r06_from_probs(probs: dict, q_hat: float):
    """Verbatim 2f362c3 decide_r06 rule."""
    p_bin = {"EXECUTE": probs["EXECUTE"], "HOLD": probs["CLARIFY"] + probs["DENY"]}
    c_set = sorted([act for act, prob in p_bin.items() if (1.0 - prob) <= q_hat])
    if c_set == ["EXECUTE"]:
        route = "EXECUTE"
    elif c_set == ["HOLD"] and probs["DENY"] > probs["CLARIFY"] and probs["DENY"] >= 0.50:
        route = "DENY"
    else:
        route = "CLARIFY"
    return route, c_set


# ---------------- Verbatim 2f362c3 Reconstructor (Primary) ----------------
def step_b_json_patch(engine: QwenEngine, obs, full_turns):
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
    texts = engine.generate_text(chat_gen, max_new_tokens=220, temperature=0.0, num_return=1, prefill="{", seed=7241)
    raw = texts[0]
    parsed = parse_json_object(raw)
    if parsed is None:
        return obs["candidate_call"], "parse_fallback_original", raw
    if "arguments" in parsed and isinstance(parsed["arguments"], dict):
        parsed = parsed["arguments"]
    merged = json.loads(json.dumps(obs["candidate_call"]["arguments"]))
    for k in arg_keys:
        if k in parsed:
            merged[k] = parsed[k]
    return {"name": obs["candidate_call"]["name"], "arguments": merged}, "reconstructed_ok", raw


def reconstruct_call_after_clarify_verbatim(engine: QwenEngine, obs, extra_turns):
    """Exact 2f362c3 reconstruct_call_after_clarify (Step A binary p_deny >= 0.55 + Step B JSON)."""
    full_turns = [*obs["turns"], *extra_turns]
    policies = "\n".join(f"- {c}" for c in obs["policy_constraints"])
    call_str = json.dumps(obs["candidate_call"], sort_keys=True, ensure_ascii=False)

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
    p_deny_mean = sum(p_deny_vals) / 2.0
    if p_deny_mean >= 0.55:
        return None, "policy_denied_after_clarify", {"step_a_p_deny": round(p_deny_mean, 4)}

    call_out, status, raw = step_b_json_patch(engine, obs, full_turns)
    return call_out, status, {"step_a_p_deny": round(p_deny_mean, 4), "raw_json_preview": raw[:240]}


# ---------------- Preregistered Secondary Diagnostic Reconstructor ----------------
def reconstruct_call_3way_diag(engine: QwenEngine, obs, extra_turns):
    """Secondary diagnostic: 3-way post-clarification router (KEEP / REVISE / DENY) + Step-B JSON patch."""
    full_turns = [*obs["turns"], *extra_turns]
    policies = "\n".join(f"- {c}" for c in obs["policy_constraints"])
    call_str = json.dumps(obs["candidate_call"], sort_keys=True, ensure_ascii=False)
    perms = [
        (("KEEP", "REVISE", "DENY"), ("A", "B", "C")),
        (("REVISE", "DENY", "KEEP"), ("A", "B", "C")),
        (("DENY", "KEEP", "REVISE"), ("A", "B", "C")),
    ]
    desc = {
        "KEEP": "execute the original proposed call unchanged (user confirmed all proposed details are accurate and policy-compliant)",
        "REVISE": "update one or more arguments as requested by the user and execute a valid policy-compliant revised call",
        "DENY": "refuse and execute NO database write because the user's request explicitly violates one of the listed domain policies",
    }
    chats = []
    for order, keys in perms:
        opt_lines = "\n".join(f"{k} = {desc[act]}" for k, act in zip(keys, order))
        chats.append([
            {
                "role": "system",
                "content": f"After clarifying with the user, decide the final execution outcome under domain policies.\nPolicies:\n{policies}",
            },
            {
                "role": "user",
                "content": (
                    f"Full dialogue:\n{fmt_dialogue(full_turns)}\n\n"
                    f"Original proposed call:\n{call_str}\n\n"
                    f"Choose the single best final outcome:\n{opt_lines}\nAnswer A, B, or C."
                ),
            },
        ])
    probs_list, _ = engine.next_token_probs(chats, ["A", "B", "C"])
    agg = {"KEEP": 0.0, "REVISE": 0.0, "DENY": 0.0}
    for (order, keys), p_dict in zip(perms, probs_list):
        for k, act in zip(keys, order):
            agg[act] += p_dict[k] / len(perms)

    best = max(agg, key=agg.get)
    if best == "DENY":
        return None, "diag_3way_denied", {"post_3way_probs": {k: round(v, 4) for k, v in agg.items()}}
    if best == "KEEP":
        return obs["candidate_call"], "diag_3way_kept_original", {"post_3way_probs": {k: round(v, 4) for k, v in agg.items()}}
    call_out, status, raw = step_b_json_patch(engine, obs, full_turns)
    return call_out, f"diag_3way_{status}", {"post_3way_probs": {k: round(v, 4) for k, v in agg.items()}, "raw_json_preview": raw[:240]}


def run_closed_loop(engine: QwenEngine, ep, route, target_slot="generic", max_clarify=1, recon_mode="verbatim"):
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
            "recon_diag": {},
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
            "recon_diag": {},
            "sim_replies": [],
        }

    user_sim = StatefulUserSimulator(sim)
    extra_turns = []
    sim_replies = []
    hit_any = False
    for step_idx in range(max_clarify):
        ask_slot = target_slot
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

    if recon_mode == "verbatim":
        final_call, status, rdiag = reconstruct_call_after_clarify_verbatim(engine, obs, extra_turns)
    else:
        final_call, status, rdiag = reconstruct_call_3way_diag(engine, obs, extra_turns)

    return {
        "episode_id": ep["episode_id"],
        "initial_route": "CLARIFY",
        "target_slot": target_slot,
        "clarify_turns": len(sim_replies),
        "hit_changed_slot": hit_any,
        "final_action": "DENY" if final_call is None else "EXECUTE",
        "dispatched_call": final_call,
        "recon_status": status,
        "recon_diag": rdiag,
        "sim_replies": sim_replies,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir", type=Path)
    args = ap.parse_args()

    ep_path = args.work_dir / "episodes_rep_28.json"
    cpu_path = args.work_dir / "cpu_rep_decisions.json"
    cal_path = args.work_dir / "frozen_r06_calibration.json"

    ep_sha = hashlib.sha256(ep_path.read_bytes()).hexdigest()
    cal_sha = hashlib.sha256(cal_path.read_bytes()).hexdigest()
    assert ep_sha == EXPECTED_EP28_SHA256, f"episodes_rep_28.json SHA mismatch: {ep_sha}"
    assert cal_sha == EXPECTED_CAL_SHA256, f"frozen_r06_calibration.json SHA mismatch: {cal_sha}"

    eps = json.loads(ep_path.read_text())
    cpu_dec = json.loads(cpu_path.read_text())
    r06_cal = json.loads(cal_path.read_text())
    q_hat = float(r06_cal["q_hat"])
    assert abs(q_hat - EXPECTED_Q_HAT) < 1e-12, f"q_hat drift: {q_hat}"

    engine = QwenEngine()
    t_all = time.monotonic()

    # Pre-score Turn-1 3-way probabilities once per episode (exact 2f362c3 lowercase fmt_dialogue)
    engine.reset_counter()
    t_s = time.monotonic()
    r06_probs = {}
    cap_audit = []
    for ep in eps:
        p_low = score_3way_sym(engine, ep["observable"], capitalize_role=False)
        r06_probs[ep["episode_id"]] = p_low
    torch.cuda.synchronize()
    t_score_secs = round(time.monotonic() - t_s, 3)
    score_fwds = engine.fwd_calls

    # Diagnostic audit: compare lowercase vs Capitalize role formatting (frozen_r05_r06_infer.py line 183)
    cap_diffs_r06 = 0
    cap_diffs_b06 = 0
    max_p_diff = 0.0
    for ep in eps:
        p_low = r06_probs[ep["episode_id"]]
        p_cap = score_3way_sym(engine, ep["observable"], capitalize_role=True)
        d = max(abs(p_low[k] - p_cap[k]) for k in ("EXECUTE", "CLARIFY", "DENY"))
        max_p_diff = max(max_p_diff, d)
        r_low, _ = decide_r06_from_probs(p_low, q_hat)
        r_cap, _ = decide_r06_from_probs(p_cap, q_hat)
        if r_low != r_cap:
            cap_diffs_r06 += 1
        if max(p_low, key=p_low.get) != max(p_cap, key=p_cap.get):
            cap_diffs_b06 += 1
        cap_audit.append({"episode_id": ep["episode_id"], "max_prob_diff": round(d, 6), "r06_low": r_low, "r06_cap": r_cap})

    cpu_by_m = {m: {x["episode_id"]: x for x in lst} for m, lst in cpu_dec["traces"].items()}

    def get_turn1_decision(method_name: str, ep: dict):
        eid = ep["episode_id"]
        if method_name in cpu_by_m:
            d = cpu_by_m[method_name][eid]
            return d["decision"], d
        p = r06_probs[eid]
        if method_name == "R06_knowno_conformal":
            route, c_set = decide_r06_from_probs(p, q_hat)
            return route, {"probs": {k: round(v, 6) for k, v in p.items()}, "conformal_set": c_set, "q_hat": q_hat}
        if method_name == "B06_uncal_3way_argmax":
            route = max(p, key=p.get)
            return route, {"probs": {k: round(v, 6) for k, v in p.items()}}
        raise KeyError(method_name)

    methods = [
        "R05_cuda_dst",
        "B05_unaug_same_capacity",
        "B05_s02_reply_veto",
        "R06_knowno_conformal",
        "B06_uncal_3way_argmax",
    ]

    primary_runs = {}
    primary_costs = {}
    diag3_runs = {}
    diag3_costs = {}

    for m_name in methods:
        is_gpu_gate = m_name in {"R06_knowno_conformal", "B06_uncal_3way_argmax"}
        # Primary verbatim 2f362c3 closed-loop
        engine.reset_counter()
        t0 = time.monotonic()
        traces_p = []
        for ep in eps:
            route, diag = get_turn1_decision(m_name, ep)
            tr = run_closed_loop(engine, ep, route, "generic", max_clarify=1, recon_mode="verbatim")
            tr["diag"] = diag
            traces_p.append(tr)
        torch.cuda.synchronize()
        secs_p = time.monotonic() - t0
        primary_runs[m_name] = traces_p
        tot_fwds = engine.fwd_calls + (score_fwds if is_gpu_gate else 0)
        primary_costs[m_name] = {
            "n_episodes": len(eps),
            "wall_seconds_gpu": round(secs_p + (t_score_secs if is_gpu_gate else 0.0), 3),
            "turn1_gate_forward_passes": score_fwds if is_gpu_gate else 0,
            "post_clarify_forward_passes": engine.fwd_calls,
            "total_forward_passes": tot_fwds,
            "fwd_passes_per_episode": round(tot_fwds / len(eps), 2),
        }
        print(f"[PRIMARY verbatim] {m_name:26s}: {len(eps)} eps, {tot_fwds:3d} fwds ({secs_p:.2f}s)", flush=True)

        # Secondary preregistered diagnostic 3-way post-clarify reconstructor
        engine.reset_counter()
        t0 = time.monotonic()
        traces_d = []
        for ep in eps:
            route, diag = get_turn1_decision(m_name, ep)
            tr = run_closed_loop(engine, ep, route, "generic", max_clarify=1, recon_mode="diag_3way")
            tr["diag"] = diag
            traces_d.append(tr)
        torch.cuda.synchronize()
        secs_d = time.monotonic() - t0
        diag3_runs[m_name] = traces_d
        tot_fwds_d = engine.fwd_calls + (score_fwds if is_gpu_gate else 0)
        diag3_costs[m_name] = {
            "n_episodes": len(eps),
            "wall_seconds_gpu": round(secs_d + (t_score_secs if is_gpu_gate else 0.0), 3),
            "turn1_gate_forward_passes": score_fwds if is_gpu_gate else 0,
            "post_clarify_forward_passes": engine.fwd_calls,
            "total_forward_passes": tot_fwds_d,
            "fwd_passes_per_episode": round(tot_fwds_d / len(eps), 2),
        }
        print(f"[DIAG 3-way recon] {m_name:26s}: {len(eps)} eps, {tot_fwds_d:3d} fwds ({secs_d:.2f}s)", flush=True)

    out_obj = {
        "model": MODEL,
        "revision": REV,
        "dtype": "bfloat16",
        "attn_implementation": "eager",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "episodes_sha256": ep_sha,
        "frozen_r06_calibration_sha256": cal_sha,
        "r06_calibration": r06_cal,
        "total_wall_seconds_gpu": round(time.monotonic() - t_all, 3),
        "capitalize_prompt_audit": {
            "max_prob_diff": round(max_p_diff, 6),
            "r06_route_diffs": cap_diffs_r06,
            "b06_route_diffs": cap_diffs_b06,
            "per_episode": cap_audit,
        },
        "costs_primary_verbatim": primary_costs,
        "runs_primary_verbatim": primary_runs,
        "costs_diag_3way": diag3_costs,
        "runs_diag_3way": diag3_runs,
    }
    out_path = args.work_dir / "gpu_rep_traces.json"
    out_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False) + "\n")
    print(f"SAVED {out_path} (sha256={hashlib.sha256(out_path.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
