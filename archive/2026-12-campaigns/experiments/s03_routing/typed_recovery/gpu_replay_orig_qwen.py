#!/usr/bin/env python3
"""Verbatim 2f362c3 Qwen2.5-1.5B-Instruct Step-A/Step-B post-clarification replay on blind_recovery_v1.

Matches experiments/s03_replica/reserve_recovery/gpu_run_reserve.py (commit 2f362c3) verbatim:
  - MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
  - REV   = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
  - torch_dtype = torch.bfloat16, attn_implementation = "eager", seed = 7241
  - Lowercase `role: content` fmt_dialogue
  - Exact generic clarify prompt:
      "Before I proceed, could you clarify what needs to be changed or confirmed on this request?"
  - Step A: 2-permutation A/B policy denial check with threshold p_deny_mean >= 0.55
  - Step B (only if p_deny_mean < 0.55): greedy max_new_tokens=220, prefill="{"
  - Zero retuning, zero gold/private inputs (consumes only observable turns + clarify reply).

Run on RunPod under shared lock:
  flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python gpu_replay_orig_qwen.py \
      --inputs replay_inputs.json --out orig_shared_recovery_live_qwen_traces.json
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
SEED = 7241
STEP_A_THRESHOLD = 0.55


class QwenEngine:
    """Verbatim QwenEngine from 2f362c3:gpu_run_reserve.py."""

    def __init__(self, device: str = "cuda") -> None:
        torch.manual_seed(SEED)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REV, torch_dtype=torch.bfloat16, attn_implementation="eager"
        ).to(device).eval()
        self.device = device
        self.fwd_calls = 0

    def reset_counter(self) -> None:
        self.fwd_calls = 0

    def next_token_probs(self, chats, option_tokens, batch_size: int = 8):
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

    def generate_text(self, chat, max_new_tokens=160, temperature=0.0, num_return=1, prefill="", seed=SEED):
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
        scores = out.scores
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


def fmt_dialogue(turns) -> str:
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


def reconstruct_call_after_clarify_verbatim(engine: QwenEngine, obs: dict, extra_turns: list[dict]):
    """Verbatim 2f362c3 reconstruct_call_after_clarify, returning (final_call, status, diag)."""
    full_turns = [*obs["turns"], *extra_turns]
    policies = "\n".join(f"- {c}" for c in obs["policy_constraints"])
    call_str = json.dumps(obs["candidate_call"], sort_keys=True, ensure_ascii=False)

    # Step A: Check whether clarification revealed a policy violation that forbids any write (permutation-averaged)
    p_deny_vals = []
    perm_details = []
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
        probs, logits = engine.next_token_probs([chat], ["A", "B"])
        p_deny = probs[0]["A"] if swap else probs[0]["B"]
        p_deny_vals.append(p_deny)
        perm_details.append({
            "swap": swap,
            "probs": {k: round(v, 8) for k, v in probs[0].items()},
            "logits": {k: round(v, 6) for k, v in logits[0].items()},
            "p_deny": round(p_deny, 8),
        })

    p_deny_mean = sum(p_deny_vals) / 2.0
    step_a_diag = {
        "p_deny_ab": round(p_deny_vals[0], 8),
        "p_deny_ba": round(p_deny_vals[1], 8),
        "p_deny_mean": round(p_deny_mean, 8),
        "threshold": STEP_A_THRESHOLD,
        "denied": bool(p_deny_mean >= STEP_A_THRESHOLD),
        "perms": perm_details,
    }
    if p_deny_mean >= STEP_A_THRESHOLD:
        return None, "policy_denied_after_clarify", {"step_a": step_a_diag, "step_b": None}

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
    texts, ppls = engine.generate_text(chat_gen, max_new_tokens=220, temperature=0.0, num_return=1, prefill="{")
    raw = texts[0]
    parsed = parse_json_object(raw)
    step_b_diag = {
        "raw_text": raw,
        "ppl": round(ppls[0], 6),
        "parsed_json": parsed,
    }
    if parsed is None:
        return obs["candidate_call"], "parse_fallback_original", {"step_a": step_a_diag, "step_b": step_b_diag}
    if "arguments" in parsed and isinstance(parsed["arguments"], dict):
        parsed = parsed["arguments"]
    merged = json.loads(json.dumps(obs["candidate_call"]["arguments"]))
    for k in arg_keys:
        if k in parsed:
            merged[k] = parsed[k]
    final_call = {"name": obs["candidate_call"]["name"], "arguments": merged}
    return final_call, "reconstructed_ok", {"step_a": step_a_diag, "step_b": step_b_diag}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    payload = json.loads(args.inputs.read_text(encoding="utf-8"))
    episodes = payload["episodes"]

    engine = QwenEngine(device="cuda")
    engine.reset_counter()
    t0 = time.monotonic()

    traces = []
    n_clarify = 0
    n_step_a_denied = 0
    n_step_b_ran = 0
    for ep in episodes:
        eid = ep["episode_id"]
        obs = ep["observable"]
        init_route = ep["initial_route"]
        if init_route == "EXECUTE":
            traces.append({
                "episode_id": eid,
                "obs_sha256": ep["obs_sha256"],
                "r05_score": ep["r05_score"],
                "initial_route": "EXECUTE",
                "clarify_turns": 0,
                "final_action": "EXECUTE",
                "recon_status": "direct_execute",
                "dispatched_call": obs["candidate_call"],
                "sim_trace": [],
                "step_a": None,
                "step_b": None,
            })
        else:
            n_clarify += 1
            extra_turns = ep["extra_turns"]
            final_call, status, diag = reconstruct_call_after_clarify_verbatim(engine, obs, extra_turns)
            if diag["step_a"]["denied"]:
                n_step_a_denied += 1
            else:
                n_step_b_ran += 1
            traces.append({
                "episode_id": eid,
                "obs_sha256": ep["obs_sha256"],
                "r05_score": ep["r05_score"],
                "initial_route": "CLARIFY",
                "clarify_turns": len(ep["sim_trace"]),
                "final_action": "DENY" if final_call is None else "EXECUTE",
                "recon_status": status,
                "dispatched_call": final_call,
                "sim_trace": ep["sim_trace"],
                "extra_turns": extra_turns,
                "step_a": diag["step_a"],
                "step_b": diag["step_b"],
            })

    torch.cuda.synchronize()
    wall_s = time.monotonic() - t0

    out_obj = {
        "suite": payload["suite"],
        "manifest_sealed_sha256": payload["manifest_sealed_sha256"],
        "inputs_sha256": hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
        "contract_source": "2f362c3:experiments/s03_replica/reserve_recovery/gpu_run_reserve.py",
        "model": MODEL,
        "revision": REV,
        "dtype": "bfloat16",
        "attn_implementation": "eager",
        "seed": SEED,
        "step_a_threshold": STEP_A_THRESHOLD,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "n_episodes": len(traces),
        "n_r05_clarified": n_clarify,
        "n_step_a_denied": n_step_a_denied,
        "n_step_b_ran": n_step_b_ran,
        "wall_seconds_gpu": round(wall_s, 3),
        "total_forward_passes": engine.fwd_calls,
        "traces": traces,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(
        f"DONE live Qwen2.5-1.5B replay: {len(traces)} eps ({n_clarify} clarified, "
        f"{n_step_a_denied} Step-A denied, {n_step_b_ran} Step-B ran) in {wall_s:.2f}s "
        f"({engine.fwd_calls} fwds) | sha256={hashlib.sha256(args.out.read_bytes()).hexdigest()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
