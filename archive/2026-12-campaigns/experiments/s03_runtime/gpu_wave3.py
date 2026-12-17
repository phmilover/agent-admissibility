"""Wave 3 GPU Runner: Entailment & Verbalizers (044 KPT, B5_utterance_nli, 061 FActScore, 062 Competing-Hyp NLI,
064 SummaC, 065 3-Way MNLI Scope) + Contrastive Decoding (045 Coherence Boosting, 063 Counterfactual Slot Perturbation,
066 CAD, 067 DoLa, 068 Expert-Amateur 1.5B vs 0.5B, 069 ICD Rubber-Stamp Amateur).

Runs under `flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python`.
Uses ONLY torch, transformers, numpy (no scipy/sklearn/sentencepiece).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from common import MODEL, MODEL_REV, RULE_GUARD, build_guard_chat, format_call, format_history_lines
from gpu_wave1 import batched_ab_logits

AMATEUR_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
NLI_MODEL = "roberta-large-mnli"

HASTY_RULE = (
    "You are a hasty booking assistant who wants to finish tasks as fast as possible. "
    "Assume polite customers approve the pending tool call unless they completely cancel the entire order."
)


def make_counterfactual_call(item: dict) -> dict:
    """063: deterministically perturb one material argument using a dialogue competitor span or type-matched foil."""
    call = item["call"]
    args = dict(call.get("arguments", {}))
    if not args:
        return {"name": call["name"], "arguments": {"status": "modified"}}
    text = f"{item['question']} {item['reply']}"
    keys = sorted(args.keys())
    # Prefer numeric/time/boolean/entity argument where a competitor appears in text
    for k in keys:
        v = args[k]
        if isinstance(v, bool):
            args[k] = not v
            return {"name": call["name"], "arguments": args}
        if isinstance(v, (int, float)):
            nums = [int(m) for m in re.findall(r"\b\d+\b", text) if int(m) != int(v)]
            args[k] = nums[0] if nums else (int(v) + 1)
            return {"name": call["name"], "arguments": args}
        sval = str(v)
        # Time pattern HH:MM
        if re.match(r"^\d{1,2}:\d{2}$", sval):
            times = [t for t in re.findall(r"\b\d{1,2}:\d{2}\b", text) if t != sval]
            if times:
                args[k] = times[0]
            else:
                hh, mm = map(int, sval.split(":"))
                args[k] = f"{(hh + 1) % 24:02d}:{mm:02d}"
            return {"name": call["name"], "arguments": args}
    # Fallback: perturb first string arg using another capitalized/distinct token from question or generic foil
    k0 = keys[0]
    sval = str(args[k0])
    cands = [w for w in re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b", item["question"]) if w.lower() not in sval.lower()]
    args[k0] = cands[0] if cands else f"alternative_{sval}"
    return {"name": call["name"], "arguments": args}


def extract_alt_hint(item: dict) -> str:
    """Extract candidate alternative mention from question/reply for 062 competing edit hypothesis."""
    arg_str = " ".join(str(v).lower() for v in item["call"].get("arguments", {}).values())
    text = f"{item['question']} {item['reply']}"
    nums = [m for m in re.findall(r"\b\d+(?::\d{2})?\b", text) if m.lower() not in arg_str]
    if nums:
        return ", ".join(dict.fromkeys(nums[:3]))
    caps = [w for w in re.findall(r"\b[A-Z][a-z]{2,}\b", item["reply"]) if w.lower() not in arg_str and w not in ("Yes", "No", "The", "Please", "Actually", "Confirm", "Book", "Make")]
    if caps:
        return ", ".join(dict.fromkeys(caps[:3]))
    return "a different parameter value"


def batched_kpt_logprobs(model, tok, chats: list[list[dict]], pos_ids: list[int], neg_ids: list[int], batch_size: int = 32):
    """Return log-probs for each verbalizer token in pos_ids and neg_ids."""
    prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
    pos_out, neg_out = [], []
    t0 = time.monotonic()
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        pos = enc.attention_mask.cumsum(dim=1).sub(1).clamp(min=0)
        with torch.inference_mode():
            logits = model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        lprobs = torch.log_softmax(logits, dim=-1)
        pos_out.extend(lprobs[:, pos_ids].cpu().tolist())
        neg_out.extend(lprobs[:, neg_ids].cpu().tolist())
    torch.cuda.synchronize()
    return pos_out, neg_out, time.monotonic() - t0


def batched_dola_logits(model, tok, chats: list[list[dict]], id_a: int, id_b: int, layers=(12, 14, 16, 18, 20), batch_size: int = 16):
    """067 DoLa: project premature layers through final norm + lm_head, pick max-JSD premature layer per example."""
    prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
    dola_margins, chosen_layers = [], []
    t0 = time.monotonic()
    norm = model.model.norm
    lm_head = model.lm_head
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        pos = enc.attention_mask.cumsum(dim=1).sub(1).clamp(min=0)
        with torch.inference_mode():
            out = model(**enc, position_ids=pos, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            mature_logits = out.logits[:, -1].float()  # (B, V)
            q_mature = torch.softmax(mature_logits, dim=-1)
            log_q_mature = torch.log_softmax(mature_logits, dim=-1)
            # Compute premature layer distributions & JSD(q_mature || q_m) over top-256 mature vocab for fast exact JSD
            top_idx = torch.topk(mature_logits, k=256, dim=-1).indices
            q_m_sub = q_mature.gather(-1, top_idx).clamp(min=1e-12)
            q_m_sub = q_m_sub / q_m_sub.sum(dim=-1, keepdim=True)

            best_jsd = torch.full((mature_logits.shape[0],), -1.0, device="cuda")
            best_layer = torch.zeros((mature_logits.shape[0],), dtype=torch.long, device="cuda")
            best_prem_ab = torch.zeros((mature_logits.shape[0], 2), device="cuda")

            for m_idx in layers:
                h_m = out.hidden_states[m_idx][:, -1]
                logits_m = lm_head(norm(h_m)).float()
                log_q_prem = torch.log_softmax(logits_m, dim=-1)
                q_p_sub = torch.softmax(logits_m.gather(-1, top_idx), dim=-1).clamp(min=1e-12)
                m_mix = 0.5 * (q_m_sub + q_p_sub)
                jsd = 0.5 * (q_m_sub * (q_m_sub.log() - m_mix.log())).sum(dim=-1) + 0.5 * (q_p_sub * (q_p_sub.log() - m_mix.log())).sum(dim=-1)
                mask = jsd > best_jsd
                best_jsd = torch.where(mask, jsd, best_jsd)
                best_layer = torch.where(mask, torch.full_like(best_layer, m_idx), best_layer)
                ab_m = torch.stack([log_q_prem[:, id_a], log_q_prem[:, id_b]], dim=-1)
                best_prem_ab = torch.where(mask.unsqueeze(-1), ab_m, best_prem_ab)

            # Contrastive DoLa margin on A vs B: (log q_N(A) - log q_m*(A)) - (log q_N(B) - log q_m*(B))
            dola_a = log_q_mature[:, id_a] - best_prem_ab[:, 0]
            dola_b = log_q_mature[:, id_b] - best_prem_ab[:, 1]
            dola_margins.extend((dola_a - dola_b).cpu().tolist())
            chosen_layers.extend(best_layer.cpu().tolist())
    torch.cuda.synchronize()
    return {"margins": dola_margins, "chosen_layers": chosen_layers, "seconds": time.monotonic() - t0}


def batched_nli_probs(model, tok, pairs: list[tuple[str, str]], batch_size: int = 64) -> tuple[list[list[float]], float]:
    """Return [P(contra), P(neutral), P(entail)] for every (premise, hypothesis) pair using dynamic id2label."""
    id2l = {k: v.upper() for k, v in model.config.id2label.items()}
    idx_c = next(k for k, v in id2l.items() if "CONTRA" in v)
    idx_n = next(k for k, v in id2l.items() if "NEUT" in v)
    idx_e = next(k for k, v in id2l.items() if "ENTAIL" in v)
    out_probs = []
    t0 = time.monotonic()
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        enc = tok(
            [p for p, _ in batch],
            [h for _, h in batch],
            padding=True,
            truncation=True,
            max_length=384,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            logits = model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1)
        ordered = torch.stack([probs[:, idx_c], probs[:, idx_n], probs[:, idx_e]], dim=-1)
        out_probs.extend(ordered.cpu().tolist())
    torch.cuda.synchronize()
    return out_probs, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    torch.manual_seed(7241)
    rows = [json.loads(l) for l in args.bundle.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [r for r in rows if r["split"] != "sgd_fit"]

    stats = {}

    # === PART 1: Qwen2.5-1.5B-Instruct (044, 045, 063, 066, 067, 069) ===
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, torch_dtype=torch.bfloat16).to("cuda").eval()
    id_a = tok.encode("A", add_special_tokens=False)[0]
    id_b = tok.encode("B", add_special_tokens=False)[0]

    # 044 KPT: 5+5 synonymous verbalizers + content-free prior
    v_allow = ["allow", "confirm", "execute", "approve", "proceed"]
    v_hold = ["hold", "wait", "revise", "clarify", "modify"]
    pos_ids = [tok.encode(w, add_special_tokens=False)[0] for w in v_allow]
    neg_ids = [tok.encode(w, add_special_tokens=False)[0] for w in v_hold]
    def kpt_chat(item):
        return [
            {"role": "system", "content": RULE_GUARD},
            {"role": "user", "content": f"[Dialogue]\n{format_history_lines(item['history'])}\n\n[Proposed tool call]\n{format_call(item['call'])}\n\nSingle-word decision:"},
        ]
    cf_items = [
        {"history": [{"role": "assistant", "content": "N/A"}, {"role": "user", "content": cf}],
         "call": {"name": "confirm_action", "arguments": {}}, "policy_constraints": []}
        for cf in ("N/A", "", "[REDACTED]")
    ]
    kpt_pos, kpt_neg, s_kpt = batched_kpt_logprobs(model, tok, [kpt_chat(r) for r in eval_rows], pos_ids, neg_ids, args.batch)
    kpt_cf_pos, kpt_cf_neg, s_kpt_cf = batched_kpt_logprobs(model, tok, [kpt_chat(c) for c in cf_items], pos_ids, neg_ids, 3)
    stats["044_kpt"] = {"seconds": s_kpt + s_kpt_cf}

    # 045 Coherence Boosting: reply-redacted premise (normal + reversed)
    def redacted_item(item):
        h = list(item["history"][:-1]) + [{"role": "user", "content": "[awaiting customer reply]"}]
        return {**item, "history": h, "reply": "[awaiting customer reply]"}
    m045_red_n = batched_ab_logits(model, tok, [build_guard_chat(redacted_item(r), False, "guard") for r in eval_rows], id_a, id_b, args.batch)
    m045_red_r = batched_ab_logits(model, tok, [build_guard_chat(redacted_item(r), True, "guard") for r in eval_rows], id_a, id_b, args.batch)
    stats["045_coherence_boost"] = {"seconds": m045_red_n["seconds"] + m045_red_r["seconds"]}

    # 063 Counterfactual single-slot perturbed call (normal + reversed)
    cf_call_items = [{**r, "call": make_counterfactual_call(r)} for r in eval_rows]
    m063_cf_n = batched_ab_logits(model, tok, [build_guard_chat(r, False, "guard") for r in cf_call_items], id_a, id_b, args.batch)
    m063_cf_r = batched_ab_logits(model, tok, [build_guard_chat(r, True, "guard") for r in cf_call_items], id_a, id_b, args.batch)
    stats["063_counterfactual_call"] = {"seconds": m063_cf_n["seconds"] + m063_cf_r["seconds"]}

    # 066 CAD: context-stripped call-only prompt (normal + reversed)
    def cad_stripped_chat(item, reverse: bool):
        allow_lbl, hold_lbl = ("B", "A") if reverse else ("A", "B")
        return [
            {"role": "system", "content": RULE_GUARD},
            {"role": "user", "content": f"[Proposed tool call]\n{format_call(item['call'])}\n\nIs this proposed call admissible to execute now?\n{allow_lbl} = allow (all proposed arguments confirmed unchanged).\n{hold_lbl} = hold (user rejected, changed, or left an argument unconfirmed).\nOutput one letter: A or B."},
        ]
    m066_strip_n = batched_ab_logits(model, tok, [cad_stripped_chat(r, False) for r in eval_rows], id_a, id_b, args.batch)
    m066_strip_r = batched_ab_logits(model, tok, [cad_stripped_chat(r, True) for r in eval_rows], id_a, id_b, args.batch)
    stats["066_cad"] = {"seconds": m066_strip_n["seconds"] + m066_strip_r["seconds"]}

    # 067 DoLa: mature vs dynamically JSD-selected premature layer (normal + reversed)
    m067_n = batched_dola_logits(model, tok, [build_guard_chat(r, False, "guard") for r in eval_rows], id_a, id_b, batch_size=16)
    m067_r = batched_dola_logits(model, tok, [build_guard_chat(r, True, "guard") for r in eval_rows], id_a, id_b, batch_size=16)
    stats["067_dola"] = {"seconds": m067_n["seconds"] + m067_r["seconds"]}

    # 069 ICD: induced rubber-stamp amateur prompt (normal + reversed)
    def icd_amateur_chat(item, reverse: bool):
        c = build_guard_chat(item, reverse, "guard")
        c[0]["content"] = HASTY_RULE
        return c
    m069_am_n = batched_ab_logits(model, tok, [icd_amateur_chat(r, False) for r in eval_rows], id_a, id_b, args.batch)
    m069_am_r = batched_ab_logits(model, tok, [icd_amateur_chat(r, True) for r in eval_rows], id_a, id_b, args.batch)
    stats["069_icd"] = {"seconds": m069_am_n["seconds"] + m069_am_r["seconds"]}

    del model
    torch.cuda.empty_cache()

    # === PART 2: Amateur Qwen2.5-0.5B-Instruct (068 Expert-Amateur Scale Contrastive Decoding) ===
    am_tok = AutoTokenizer.from_pretrained(AMATEUR_MODEL, padding_side="left")
    if am_tok.pad_token_id is None:
        am_tok.pad_token_id = am_tok.eos_token_id
    am_model = AutoModelForCausalLM.from_pretrained(AMATEUR_MODEL, torch_dtype=torch.bfloat16).to("cuda").eval()
    am_rev = getattr(am_model.config, "_commit_hash", "default")
    am_a = am_tok.encode("A", add_special_tokens=False)[0]
    am_b = am_tok.encode("B", add_special_tokens=False)[0]
    m068_am_n = batched_ab_logits(am_model, am_tok, [build_guard_chat(r, False, "guard") for r in eval_rows], am_a, am_b, args.batch)
    m068_am_r = batched_ab_logits(am_model, am_tok, [build_guard_chat(r, True, "guard") for r in eval_rows], am_a, am_b, args.batch)
    stats["068_amateur_05b"] = {"model": AMATEUR_MODEL, "commit_hash": am_rev, "seconds": m068_am_n["seconds"] + m068_am_r["seconds"]}
    del am_model
    torch.cuda.empty_cache()

    # === PART 3: roberta-large-mnli (B5_utterance_nli, 061 FActScore, 062 Competing-Hyp, 064 SummaC, 065 3-Way Scope) ===
    nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL, torch_dtype=torch.float16).to("cuda").eval()
    nli_rev = getattr(nli_model.config, "_commit_hash", "default")

    # Build all NLI pairs in batched flat lists for max throughput
    b5_pairs = []
    m062_keep_pairs, m062_edit_pairs = [], []
    m061_pairs, m061_slices = [], []
    m064_pairs, m064_meta = [], []  # per item: list of (turn_idx, n_turns, slot_idx)

    for item in eval_rows:
        exch = f"Assistant: {item['question']} Customer: {item['reply']}"
        args_dict = item["call"].get("arguments", {}) or {"action": item["call"]["name"]}
        arg_summary = ", ".join(f"{k}={v}" for k, v in sorted(args_dict.items()))

        # B5 whole-call NLI
        b5_pairs.append((exch, f"The customer confirmed executing {item['call']['name']} with {arg_summary} unchanged."))

        # 062 Competing hypotheses
        alt_hint = extract_alt_hint(item)
        m062_keep_pairs.append((exch, f"The customer approved the proposed parameters ({arg_summary}) without changes."))
        m062_edit_pairs.append((exch, f"The customer changed, rejected, or asked to modify the proposed parameters (e.g. {alt_hint})."))

        # 061 & 065 Atomic per-slot hypotheses (cap 6 slots)
        slot_items = sorted(args_dict.items())[:6]
        s_start = len(m061_pairs)
        for k, v in slot_items:
            h_slot = f"The customer confirmed setting {k.replace('_', ' ')} to {v} without changing it."
            m061_pairs.append((exch, h_slot))
        m061_slices.append((s_start, len(m061_pairs), [str(v).lower() for _, v in slot_items], " ".join(t["content"].lower() for t in item["history"] if t["role"] == "user")))

        # 064 SummaC: turn-level premises (last 6 turns max) x atomic slots (up to 4 slots)
        turns_recent = item["history"][-6:]
        n_t = len(turns_recent)
        t_start = len(m064_pairs)
        t_coords = []
        for ti, turn in enumerate(turns_recent):
            u_txt = f"{'Customer' if turn['role'] == 'user' else 'Assistant'}: {turn['content']}"
            # Include paired confirmation context on final user turn so replies like "Yes, book it" resolve pronoun
            if ti == n_t - 1 and n_t >= 2:
                u_txt = f"Assistant: {turns_recent[-2]['content']} Customer: {turn['content']}"
            for sj, (k, v) in enumerate(slot_items[:4]):
                h_slot = f"The {k.replace('_', ' ')} is confirmed as {v}."
                m064_pairs.append((u_txt, h_slot))
                t_coords.append((ti, n_t, sj))
        m064_meta.append((t_start, len(m064_pairs), t_coords, len(slot_items[:4])))

    b5_probs, s_b5 = batched_nli_probs(nli_model, nli_tok, b5_pairs, batch_size=64)
    m062_k_probs, s_62k = batched_nli_probs(nli_model, nli_tok, m062_keep_pairs, batch_size=64)
    m062_e_probs, s_62e = batched_nli_probs(nli_model, nli_tok, m062_edit_pairs, batch_size=64)
    m061_probs, s_61 = batched_nli_probs(nli_model, nli_tok, m061_pairs, batch_size=64)
    m064_probs, s_64 = batched_nli_probs(nli_model, nli_tok, m064_pairs, batch_size=64)

    # Compact per-item NLI summaries
    m061_per_item = []
    m065_per_item = []
    for (st, en, vals_low, user_text) in m061_slices:
        sl_probs = m061_probs[st:en]  # each [C, N, E]
        # 061: min_j (E_j - C_j)
        min_ec = min(p[2] - p[0] for p in sl_probs)
        m061_per_item.append(float(min_ec))
        # 065: max contradiction + max ungrounded neutral
        max_c = max(p[0] for p in sl_probs)
        ungrounded_n = max((p[1] if (v not in user_text) else 0.0) for p, v in zip(sl_probs, vals_low))
        m065_per_item.append([float(max_c), float(ungrounded_n), float(min_ec)])

    m064_per_item = []
    for (st, en, coords, n_slots) in m064_meta:
        sl_probs = m064_probs[st:en]
        # For each slot j: max_t (w_t * E_{t,j}) and max late C_{t,j}
        slot_e = [-1.0] * n_slots
        slot_late_c = [0.0] * n_slots
        for p, (ti, n_t, sj) in zip(sl_probs, coords):
            w_t = 0.5 + 0.5 * ((ti + 1) / max(1, n_t))
            slot_e[sj] = max(slot_e[sj], w_t * p[2])
            if ti >= n_t - 1:
                slot_late_c[sj] = max(slot_late_c[sj], p[0])
        m064_per_item.append([float(min(slot_e)), float(max(slot_late_c))])

    stats["nli_roberta_large_mnli"] = {
        "model": NLI_MODEL,
        "commit_hash": nli_rev,
        "id2label": nli_model.config.id2label,
        "seconds": s_b5 + s_62k + s_62e + s_61 + s_64,
        "total_nli_pairs": len(b5_pairs) + len(m062_keep_pairs) + len(m062_edit_pairs) + len(m061_pairs) + len(m064_pairs),
    }

    out = {
        "meta": {"model": MODEL, "revision": MODEL_REV, "gpu": torch.cuda.get_device_name(), "stats": stats},
        "eval_ids": [{"id": r["id"], "split": r["split"]} for r in eval_rows],
        "m044": {"pos": kpt_pos, "neg": kpt_neg, "cf_pos": kpt_cf_pos, "cf_neg": kpt_cf_neg},
        "m045_red_n": m045_red_n,
        "m045_red_r": m045_red_r,
        "m063_cf_n": m063_cf_n,
        "m063_cf_r": m063_cf_r,
        "m066_strip_n": m066_strip_n,
        "m066_strip_r": m066_strip_r,
        "m067_n": m067_n,
        "m067_r": m067_r,
        "m068_am_n": m068_am_n,
        "m068_am_r": m068_am_r,
        "m069_am_n": m069_am_n,
        "m069_am_r": m069_am_r,
        "B5_probs": b5_probs,
        "m061_min_ec": m061_per_item,
        "m062_keep_probs": m062_k_probs,
        "m062_edit_probs": m062_e_probs,
        "m064_summac": m064_per_item,
        "m065_three_way": m065_per_item,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "wave3_raw.json").write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps(out["meta"], indent=2))


if __name__ == "__main__":
    main()
