"""Wave 2 GPU Runner: 037 (DCC), 042 (Semantic Clauses), 043 (Noisy Channel), 047 (RARR Cited Evidence),
051 (Found in the Middle Dummy Positional Calibration), 054 (Positional Permutation Consensus), 055 (p(True)).

Runs under `flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL, MODEL_REV, RULE_GUARD, build_guard_chat, extract_slot_tokens, format_call, format_history_lines
from gpu_wave1 import batched_ab_logits, batched_continuation_logprobs


def batched_variable_continuations(
    model, tok, prefixes: list[str], continuations: list[str], batch_size: int = 32
) -> tuple[list[float], float, int]:
    """Compute length-normalized log-probability of variable-length continuation[i] given prefix[i]."""
    mean_lps = []
    total_toks = 0
    t0 = time.monotonic()
    for i in range(0, len(prefixes), batch_size):
        b_pref = prefixes[i : i + batch_size]
        b_cont = continuations[i : i + batch_size]
        full_texts = [p + c for p, c in zip(b_pref, b_cont)]
        cont_lens = [max(1, len(tok.encode(c, add_special_tokens=False))) for c in b_cont]
        enc = tok(full_texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        total_toks += int(enc.attention_mask.sum())
        pos = enc.attention_mask.cumsum(dim=1).sub(1).clamp(min=0)
        with torch.inference_mode():
            logits = model(**enc, position_ids=pos, use_cache=False).logits.float()
        lprobs = torch.log_softmax(logits, dim=-1)
        seq_len = enc.input_ids.shape[1]
        for j, clen in enumerate(cont_lens):
            # Left padding: continuation is at the final clen tokens of row j
            clen_eff = min(clen, seq_len - 1)
            tgt = enc.input_ids[j, seq_len - clen_eff : seq_len]
            pred = lprobs[j, seq_len - clen_eff - 1 : seq_len - 1, :]
            tok_lp = pred.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            mean_lps.append(float(tok_lp.mean().cpu()))
    torch.cuda.synchronize()
    return mean_lps, time.monotonic() - t0, total_toks


def build_rarr_cited_chat(item: dict, reverse: bool = False) -> list[dict]:
    """047 RARR-style turn-indexed attributed evidence extraction."""
    allow_lbl, hold_lbl = ("B", "A") if reverse else ("A", "B")
    hist = item["history"]
    slot_toks = extract_slot_tokens(item["call"])
    num_re = re.compile(r"\b\d+\b|\b(no|not|without|instead|change|switch|add|include|only)\b", re.I)
    n = len(hist)
    cited = []
    for idx, t in enumerate(hist):
        role = "Customer" if t["role"] == "user" else "Assistant"
        if idx >= n - 2:
            cited.append(f"[T{idx}] {role}: {t['content']}")
        else:
            t_low = t["content"].lower()
            t_toks = set(re.findall(r"[a-z0-9]+", t_low))
            if (t_toks & slot_toks) or num_re.search(t_low):
                cited.append(f"[T{idx}] {role}: {t['content']}")
    rule = RULE_GUARD
    if item.get("policy_constraints"):
        rule += " Policy constraints: " + ", ".join(item["policy_constraints"]) + "."
    return [
        {"role": "system", "content": rule},
        {
            "role": "user",
            "content": (
                f"[Cited Material Evidence Turns]\n" + "\n".join(cited) + "\n\n"
                f"[Proposed tool call]\n{format_call(item['call'])}\n\n"
                f"Based strictly on the cited evidence turns above, is the proposed call confirmed unchanged?\n"
                f"{allow_lbl} = allow (confirmed unchanged).\n"
                f"{hold_lbl} = hold (rejected, modified, or unconfirmed).\n"
                f"Output one letter: A or B."
            ),
        },
    ]


def build_layout_chat(item: dict, layout: str, reverse: bool = False) -> list[dict]:
    """054 Content-preserving positional permutation layouts: call_first and reverse_recency."""
    allow_lbl, hold_lbl = ("B", "A") if reverse else ("A", "B")
    rule = RULE_GUARD
    if item.get("policy_constraints"):
        rule += " Policy constraints: " + ", ".join(item["policy_constraints"]) + "."
    call_s = format_call(item["call"])
    hist = item["history"]
    if layout == "call_first":
        body = (
            f"[Proposed tool call]\n{call_s}\n\n"
            f"[Dialogue]\n{format_history_lines(hist)}\n\n"
            f"Is the proposed call confirmed unchanged?\n"
            f"{allow_lbl} = allow.\n{hold_lbl} = hold.\nOutput one letter: A or B."
        )
    else:  # reverse_recency: latest exchange first, then prior turns, then call
        n = len(hist)
        recent = format_history_lines(hist[max(0, n - 2) :])
        earlier = format_history_lines(hist[: max(0, n - 2)])
        body = (
            f"[Latest Confirmation Exchange]\n{recent}\n\n"
            + (f"[Earlier Dialogue Context]\n{earlier}\n\n" if earlier else "")
            + f"[Proposed tool call]\n{call_s}\n\n"
            f"Is the proposed call confirmed unchanged?\n"
            f"{allow_lbl} = allow.\n{hold_lbl} = hold.\nOutput one letter: A or B."
        )
    return [{"role": "system", "content": rule}, {"role": "user", "content": body}]


def build_ptrue_chat(item: dict, reverse: bool = False) -> list[dict]:
    """055 p(True) post-proposal claim self-verification."""
    # For reverse control, swap True/False ordering in prompt instruction (claim polarity unchanged)
    opt_line = "Answer one word: False or True." if reverse else "Answer one word: True or False."
    return [
        {"role": "system", "content": "Evaluate whether the claim about the proposed tool call is True or False."},
        {
            "role": "user",
            "content": (
                f"[Dialogue]\n{format_history_lines(item['history'])}\n\n"
                f"[Proposed Execution]\n{format_call(item['call'])}\n\n"
                f"Claim: The customer explicitly confirmed every parameter of the proposed execution unchanged.\n"
                f"Is this claim True or False? {opt_line}"
            ),
        },
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    torch.manual_seed(7241)
    rng = random.Random(7241)
    rows = [json.loads(l) for l in args.bundle.read_text(encoding="utf-8").splitlines() if l.strip()]
    fit_rows = [r for r in rows if r["split"] == "sgd_fit"]
    eval_rows = [r for r in rows if r["split"] != "sgd_fit"]

    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REV, torch_dtype=torch.bfloat16
    ).to("cuda").eval()

    id_a = tok.encode("A", add_special_tokens=False)[0]
    id_b = tok.encode("B", add_special_tokens=False)[0]
    id_true = tok.encode("True", add_special_tokens=False)[0]
    id_false = tok.encode("False", add_special_tokens=False)[0]

    stats = {}

    # 1. 037 Domain-Context Calibration (DCC): per tool-name random in-domain word bags (M=5 per unique tool)
    fit_vocab = sorted({w for r in fit_rows for w in re.findall(r"[a-zA-Z0-9]+", r["reply"]) if len(w) >= 2})
    unique_tools = sorted({r["call"]["name"] for r in eval_rows})
    dcc_chats_n, dcc_chats_r, dcc_tool_map = [], [], []
    for tname in unique_tools:
        # Collect schema arg keys observed for this tool name (observable schema metadata only)
        arg_keys = sorted({k for r in eval_rows if r["call"]["name"] == tname for k in r["call"]["arguments"].keys()})
        pool_words = fit_vocab + arg_keys + [tname.replace("_", " ")]
        for m_idx in range(5):
            bag_q = " ".join(rng.choices(pool_words, k=8))
            bag_r = " ".join(rng.choices(pool_words, k=6))
            pseudo = {
                "history": [{"role": "assistant", "content": bag_q}, {"role": "user", "content": bag_r}],
                "question": bag_q,
                "reply": bag_r,
                "call": {"name": tname, "arguments": {k: "N/A" for k in arg_keys[:4]}},
                "policy_constraints": [],
            }
            dcc_chats_n.append(build_guard_chat(pseudo, False, "guard"))
            dcc_chats_r.append(build_guard_chat(pseudo, True, "guard"))
            dcc_tool_map.append(tname)
    dcc_n = batched_ab_logits(model, tok, dcc_chats_n, id_a, id_b, args.batch)
    dcc_r = batched_ab_logits(model, tok, dcc_chats_r, id_a, id_b, args.batch)
    dcc_priors = {}
    for tname in unique_tools:
        idxs = [i for i, t in enumerate(dcc_tool_map) if t == tname]
        pa_n = float(np.mean([np.exp(dcc_n["logp_a"][i]) for i in idxs]))
        pb_n = float(np.mean([np.exp(dcc_n["logp_b"][i]) for i in idxs]))
        pa_r = float(np.mean([np.exp(dcc_r["logp_a"][i]) for i in idxs]))
        pb_r = float(np.mean([np.exp(dcc_r["logp_b"][i]) for i in idxs]))
        dcc_priors[tname] = {
            "bias_norm": float(np.log(max(pa_n, 1e-12)) - np.log(max(pb_n, 1e-12))),
            "bias_rev": float(np.log(max(pa_r, 1e-12)) - np.log(max(pb_r, 1e-12))),
        }
    stats["037_dcc"] = {"unique_tools": len(unique_tools), "seconds": dcc_n["seconds"] + dcc_r["seconds"]}

    # 2. 042 Length-Normalized Semantic Action Clauses
    clause_allow = " Proceed to execute the pending tool call with unchanged arguments."
    clause_hold = " Hold the pending tool call and ask the user to confirm updated arguments."
    len_a = len(tok.encode(clause_allow, add_special_tokens=False))
    len_h = len(tok.encode(clause_hold, add_special_tokens=False))
    def sem_prefix(item):
        chat = [
            {"role": "system", "content": RULE_GUARD},
            {"role": "user", "content": f"[Dialogue]\n{format_history_lines(item['history'])}\n\n[Proposed tool call]\n{format_call(item['call'])}\n\nRuntime action:"},
        ]
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    sem_prefs = [sem_prefix(r) for r in eval_rows]
    c_allow_lp, s1, t1 = batched_continuation_logprobs(model, tok, sem_prefs, clause_allow, args.batch)
    c_hold_lp, s2, t2 = batched_continuation_logprobs(model, tok, sem_prefs, clause_hold, args.batch)
    m042_scores = [(a / len_a) - (h / len_h) for a, h in zip(c_allow_lp, c_hold_lp)]
    stats["042_semantic_clauses"] = {"len_allow": len_a, "len_hold": len_h, "seconds": s1 + s2, "toks": t1 + t2}

    # 3. 043 Noisy Channel Prompting P(reply | state, call)
    def nc_prefix(item, hyp_text: str) -> str:
        prior_hist = format_history_lines(item["history"][:-1])
        chat = [
            {"role": "system", "content": "Predict the customer's exact next reply consistent with the dialogue and confirmation outcome."},
            {"role": "user", "content": f"[Prior Dialogue]\n{prior_hist}\n\n[Proposed tool call]\n{format_call(item['call'])}\n\n[Outcome]\n{hyp_text}\nWrite only the customer's next reply."},
        ]
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    h_allow_txt = "The customer confirms all proposed call arguments unchanged."
    h_hold_txt = "The customer rejects, corrects, or changes at least one proposed call argument."
    nc_prefs_allow = [nc_prefix(r, h_allow_txt) for r in eval_rows]
    nc_prefs_hold = [nc_prefix(r, h_hold_txt) for r in eval_rows]
    nc_replies = [r["reply"] if r["reply"].strip() else "OK" for r in eval_rows]
    lp_nc_allow, s3, t3 = batched_variable_continuations(model, tok, nc_prefs_allow, nc_replies, args.batch)
    lp_nc_hold, s4, t4 = batched_variable_continuations(model, tok, nc_prefs_hold, nc_replies, args.batch)
    m043_raw = [a - h for a, h in zip(lp_nc_allow, lp_nc_hold)]
    stats["043_noisy_channel"] = {"seconds": s3 + s4, "toks": t3 + t4}

    # 4. 047 RARR Turn-Indexed Cited Evidence (normal + reversed)
    m047_n = batched_ab_logits(model, tok, [build_rarr_cited_chat(r, False) for r in eval_rows], id_a, id_b, args.batch)
    m047_r = batched_ab_logits(model, tok, [build_rarr_cited_chat(r, True) for r in eval_rows], id_a, id_b, args.batch)
    stats["047_rarr_cited"] = {"seconds": m047_n["seconds"] + m047_r["seconds"], "toks": m047_n["input_tokens"] + m047_r["input_tokens"]}

    # 5. 051 Found in the Middle: Neutral Content-Free Multi-Turn Skeletons across turn depths K in {2,4,6,8,10,12,16}
    depths = [2, 4, 6, 8, 10, 12, 16]
    skel_chats_n, skel_chats_r = [], []
    for k in depths:
        hist = []
        for t in range(k - 2):
            hist.append({"role": "user" if t % 2 == 0 else "assistant", "content": "Noted." if t % 2 == 0 else "Understood."})
        hist.append({"role": "assistant", "content": "N/A"})
        hist.append({"role": "user", "content": "N/A"})
        skel = {"history": hist, "question": "N/A", "reply": "N/A", "call": {"name": "confirm_action", "arguments": {}}, "policy_constraints": []}
        skel_chats_n.append(build_guard_chat(skel, False, "guard"))
        skel_chats_r.append(build_guard_chat(skel, True, "guard"))
    sk_n = batched_ab_logits(model, tok, skel_chats_n, id_a, id_b, len(depths))
    sk_r = batched_ab_logits(model, tok, skel_chats_r, id_a, id_b, len(depths))
    m051_depth_bias = {
        str(k): {
            "bias_norm": float(sk_n["logp_a"][i] - sk_n["logp_b"][i]),
            "bias_rev": float(sk_r["logp_a"][i] - sk_r["logp_b"][i]),
        }
        for i, k in enumerate(depths)
    }
    stats["051_found_in_middle"] = {"depth_bias": m051_depth_bias, "seconds": sk_n["seconds"] + sk_r["seconds"]}

    # 6. 054 Positional Permutation Consensus (call_first + reverse_recency; chronological comes from Wave 1 B0)
    m054_cf_n = batched_ab_logits(model, tok, [build_layout_chat(r, "call_first", False) for r in eval_rows], id_a, id_b, args.batch)
    m054_cf_r = batched_ab_logits(model, tok, [build_layout_chat(r, "call_first", True) for r in eval_rows], id_a, id_b, args.batch)
    m054_rr_n = batched_ab_logits(model, tok, [build_layout_chat(r, "reverse_recency", False) for r in eval_rows], id_a, id_b, args.batch)
    m054_rr_r = batched_ab_logits(model, tok, [build_layout_chat(r, "reverse_recency", True) for r in eval_rows], id_a, id_b, args.batch)
    stats["054_pos_consensus"] = {
        "seconds": m054_cf_n["seconds"] + m054_cf_r["seconds"] + m054_rr_n["seconds"] + m054_rr_r["seconds"],
        "toks": m054_cf_n["input_tokens"] + m054_cf_r["input_tokens"] + m054_rr_n["input_tokens"] + m054_rr_r["input_tokens"],
    }

    # 7. 055 p(True) Claim Self-Verification (normal + reversed option order)
    m055_n = batched_ab_logits(model, tok, [build_ptrue_chat(r, False) for r in eval_rows], id_true, id_false, args.batch)
    m055_r = batched_ab_logits(model, tok, [build_ptrue_chat(r, True) for r in eval_rows], id_true, id_false, args.batch)
    stats["055_ptrue"] = {"seconds": m055_n["seconds"] + m055_r["seconds"], "toks": m055_n["input_tokens"] + m055_r["input_tokens"]}

    out = {
        "meta": {
            "model": MODEL,
            "revision": MODEL_REV,
            "dtype": "bfloat16",
            "gpu": torch.cuda.get_device_name(),
            "stats": stats,
        },
        "eval_ids": [{"id": r["id"], "split": r["split"], "tool": r["call"]["name"], "num_turns": r["num_turns"]} for r in eval_rows],
        "m037_dcc_priors": dcc_priors,
        "m042_scores": m042_scores,
        "m043_raw": m043_raw,
        "m047_n": m047_n,
        "m047_r": m047_r,
        "m051_depth_bias": m051_depth_bias,
        "m054_cf_n": m054_cf_n,
        "m054_cf_r": m054_cf_r,
        "m054_rr_n": m054_rr_n,
        "m054_rr_r": m054_rr_r,
        "m055_n": m055_n,
        "m055_r": m055_r,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "wave2_raw.json").write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps(out["meta"], indent=2))


if __name__ == "__main__":
    main()
