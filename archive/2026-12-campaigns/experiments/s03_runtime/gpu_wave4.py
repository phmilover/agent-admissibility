"""Wave 4 GPU Runner: Demonstration Selection & Ordering (B4_random_icl, 040 GlobalE, 057 KATE,
058 Contrastive Minimal-Pair ICL, 059 BM25 Delexicalized, 060 Cov-R Set-Cover, 070 MMR Diverse).

Runs under `flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python`.
Uses ONLY torch, transformers, numpy (WordPiece all-MiniLM-L6-v2 via pure torch mean-pooling).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from common import MODEL, MODEL_REV, RULE_GUARD, format_call, format_history_lines
from gpu_wave1 import batched_ab_logits

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def format_demo_shot(ex: dict, allow_lbl: str, hold_lbl: str) -> str:
    lbl = allow_lbl if ex["gold"] == "allow" else hold_lbl
    return (
        f"Example:\n"
        f"Assistant: {ex['question']}\n"
        f"Customer: {ex['reply']}\n"
        f"Proposed call: {format_call(ex['call'])}\n"
        f"Decision: {lbl}"
    )


def build_icl_chat(item: dict, demo_exs: list[dict], reverse: bool = False) -> list[dict]:
    allow_lbl, hold_lbl = ("B", "A") if reverse else ("A", "B")
    rule = RULE_GUARD
    if item.get("policy_constraints"):
        rule += " Policy constraints: " + ", ".join(item["policy_constraints"]) + "."
    demos_txt = "\n\n".join(format_demo_shot(d, allow_lbl, hold_lbl) for d in demo_exs)
    hist_txt = format_history_lines(item["history"])
    call_str = format_call(item["call"])
    usr = (
        f"{demos_txt}\n\n"
        f"Now evaluate this target dialogue:\n"
        f"[Dialogue]\n{hist_txt}\n\n"
        f"[Proposed tool call]\n{call_str}\n\n"
        f"{allow_lbl} = allow (all proposed arguments confirmed unchanged).\n"
        f"{hold_lbl} = hold (user rejected, changed, or left an argument unconfirmed).\n"
        f"Decision (output one letter: A or B):"
    )
    return [{"role": "system", "content": rule}, {"role": "user", "content": usr}]


def embed_texts_minilm(texts: list[str], batch_size: int = 128) -> tuple[np.ndarray, str, float]:
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
    mod = AutoModel.from_pretrained(EMBED_MODEL).to("cuda").eval()
    rev = getattr(mod.config, "_commit_hash", "default")
    embs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = mod(**enc).last_hidden_state
            mask = enc.attention_mask.unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=-1)
        embs.append(normed.cpu().numpy())
    del mod
    torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0), rev, time.monotonic() - t0


def select_kate_and_mmr(fit_embs: np.ndarray, eval_embs: np.ndarray, fit_pool: list[dict], lam: float = 0.60):
    allow_idx = [i for i, r in enumerate(fit_pool) if r["gold"] == "allow"]
    hold_idx = [i for i, r in enumerate(fit_pool) if r["gold"] == "hold"]
    sim_eval_fit = eval_embs @ fit_embs.T  # (N_eval, N_fit)
    sim_fit_fit = fit_embs @ fit_embs.T    # (N_fit, N_fit)

    kate_sel, mmr_sel = [], []
    for qi in range(eval_embs.shape[0]):
        sims = sim_eval_fit[qi]
        # 057 KATE: top-2 allow + top-2 hold, ordered ascending (nearest last)
        ta = sorted(allow_idx, key=lambda j: sims[j], reverse=True)[:2]
        th = sorted(hold_idx, key=lambda j: sims[j], reverse=True)[:2]
        kate_sel.append([ta[1], th[1], ta[0], th[0]])

        # 070 MMR: greedy class-balanced (2 allow + 2 hold) maximizing lam*rel - (1-lam)*max_sim_to_S
        selected = []
        for cls_pool in (allow_idx, hold_idx):
            for _ in range(2):
                best_j, best_val = -1, -1e9
                for j in cls_pool:
                    if j in selected:
                        continue
                    red = max(sim_fit_fit[j, s] for s in selected) if selected else 0.0
                    val = lam * float(sims[j]) - (1.0 - lam) * float(red)
                    if val > best_val:
                        best_val = val
                        best_j = j
                selected.append(best_j)
        # Interleave [a0, h0, a1, h1]
        mmr_sel.append([selected[0], selected[2], selected[1], selected[3]])
    return kate_sel, mmr_sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--selectors", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=24)
    args = ap.parse_args()

    torch.manual_seed(7241)
    rows = [json.loads(l) for l in args.bundle.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [r for r in rows if r["split"] != "sgd_fit"]
    sel = json.loads(args.selectors.read_text(encoding="utf-8"))
    fit_pool = sel["fit_pool"]
    twins = sel["twins"]

    stats = {}

    # 1. Embed fit_pool and eval_rows with MiniLM for 057 KATE and 070 MMR
    fit_texts = [f"{r['question']} {r['reply']} {r['call']['name']}" for r in fit_pool]
    eval_texts = [f"{r['question']} {r['reply']} {r['call']['name']}" for r in eval_rows]
    all_embs, emb_rev, emb_sec = embed_texts_minilm(fit_texts + eval_texts)
    fit_embs = all_embs[: len(fit_texts)]
    eval_embs = all_embs[len(fit_texts) :]
    m057_indices, m070_indices = select_kate_and_mmr(fit_embs, eval_embs, fit_pool, lam=0.60)
    stats["embed_minilm"] = {"model": EMBED_MODEL, "commit_hash": emb_rev, "seconds": emb_sec}

    # 2. Load Qwen2.5-1.5B-Instruct
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, torch_dtype=torch.bfloat16).to("cuda").eval()
    id_a = tok.encode("A", add_special_tokens=False)[0]
    id_b = tok.encode("B", add_special_tokens=False)[0]

    # 3. 040 GlobalE: evaluate all 4! = 24 permutations of b4_fixed on 32 unlabeled sgd_cal probing rows
    cal_probe = [r for r in eval_rows if r["split"] == "sgd_cal"][:32]
    b4_fixed = sel["b4_fixed"]
    best_perm, best_ge = tuple(b4_fixed), -1.0
    t_ge = time.monotonic()
    for perm in itertools.permutations(b4_fixed):
        demos = [fit_pool[i] for i in perm]
        res_n = batched_ab_logits(model, tok, [build_icl_chat(r, demos, False) for r in cal_probe], id_a, id_b, args.batch)
        res_r = batched_ab_logits(model, tok, [build_icl_chat(r, demos, True) for r in cal_probe], id_a, id_b, args.batch)
        # Global entropy of predicted class distribution across both normal and reversed codings
        p_n = np.mean([1.0 if (a > b) else 0.0 for a, b in zip(res_n["logp_a"], res_n["logp_b"])])
        p_r = np.mean([1.0 if (b > a) else 0.0 for a, b in zip(res_r["logp_a"], res_r["logp_b"])])
        def ent(p):
            p = min(max(p, 1e-6), 1.0 - 1e-6)
            return -(p * np.log(p) + (1 - p) * np.log(1 - p))
        ge = float(0.5 * (ent(p_n) + ent(p_r)))
        if ge > best_ge:
            best_ge = ge
            best_perm = perm
    stats["040_globale_search"] = {"best_perm": list(best_perm), "best_global_entropy": best_ge, "seconds": time.monotonic() - t_ge}

    # 4. Run all 7 ICL methods (normal + reversed)
    def run_icl(name: str, per_item_demos: list[list[dict]]):
        rn = batched_ab_logits(model, tok, [build_icl_chat(r, d, False) for r, d in zip(eval_rows, per_item_demos)], id_a, id_b, args.batch)
        rr = batched_ab_logits(model, tok, [build_icl_chat(r, d, True) for r, d in zip(eval_rows, per_item_demos)], id_a, id_b, args.batch)
        stats[name] = {"seconds": rn["seconds"] + rr["seconds"], "toks": rn["input_tokens"] + rr["input_tokens"]}
        return {"norm": rn, "rev": rr}

    def demos_from_idx(idx_list_per_item: list[list[int]]) -> list[list[dict]]:
        return [[fit_pool[i] for i in idxs] for idxs in idx_list_per_item]

    # 058 Contrastive minimal pairs: each twin expands into 2 shots (keep->allow, edit->hold) => 2 twins = 4 shots
    m058_demos = []
    for twin_idxs in sel["m058_twin_indices"]:
        shots = []
        for ti in twin_idxs:
            tw = twins[ti]
            shots.append({"question": tw["question"], "reply": tw["keep_reply"], "call": tw["call"], "gold": "allow"})
            shots.append({"question": tw["question"], "reply": tw["edit_reply"], "call": tw["call"], "gold": "hold"})
        m058_demos.append(shots)

    results = {
        "B4_random_icl": run_icl("B4_random_icl", [[fit_pool[i] for i in b4_fixed] for _ in eval_rows]),
        "040": run_icl("040", [[fit_pool[i] for i in best_perm] for _ in eval_rows]),
        "057": run_icl("057", demos_from_idx(m057_indices)),
        "058": run_icl("058", m058_demos),
        "059": run_icl("059", demos_from_idx(sel["m059_indices"])),
        "060": run_icl("060", demos_from_idx(sel["m060_indices"])),
        "070": run_icl("070", demos_from_idx(m070_indices)),
    }

    out = {
        "meta": {"model": MODEL, "revision": MODEL_REV, "gpu": torch.cuda.get_device_name(), "stats": stats},
        "eval_ids": [{"id": r["id"], "split": r["split"]} for r in eval_rows],
        "results": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "wave4_raw.json").write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps(out["meta"], indent=2))


if __name__ == "__main__":
    main()
