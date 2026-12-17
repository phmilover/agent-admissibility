"""Post-freeze Taskmaster-3 corrected-label sensitivity analysis on frozen ca24679 raw predictions.

Uses validation-dove's exact audited ID sets (tm3_routing_sensitivity.json) strictly AFTER
raw predictions were frozen and committed. Zero model changes or retuning.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ENC_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENC_DIR.parents[1]
RESULTS_DIR = ENC_DIR / "results"
MANIFEST_PATH = RESULTS_DIR / "prediction_manifest.json"

ROUTING_TM3 = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing/data/taskmaster3_audited.jsonl"
)
DOVE_AUDIT = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-validation-20261202/experiments/s03_validation/tm3_audit/tm3_routing_sensitivity.json"
)


def load_verified(rel_path: str, expected_sha: str) -> list[dict]:
    raw = gzip.decompress((REPO_ROOT / rel_path).read_bytes())
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha:
        raise ValueError(f"SHA mismatch for {rel_path}")
    return [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]


def metrics_on_slice(gold_map: dict[str, str], preds: list[dict], op_key: str, keep_ids: set[str] | None = None) -> dict:
    sub = [r for r in preds if (keep_ids is None or r["id"] in keep_ids)]
    y_allow = np.array([1 if gold_map[r["id"]] == "allow" else 0 for r in sub], dtype=int)
    p_allow = np.array([1 if r[op_key] == "allow" else 0 for r in sub], dtype=int)
    sc = np.array([float(r["score"]) for r in sub], dtype=np.float64)

    n_allow = int(y_allow.sum())
    n_hold = int((y_allow == 0).sum())
    fa = int(((y_allow == 0) & (p_allow == 1)).sum())
    fh = int(((y_allow == 1) & (p_allow == 0)).sum())
    fpr = fa / max(1, n_hold)
    frr = fh / max(1, n_allow)
    j = (1.0 - fpr) - frr
    auroc = 0.5 if (len(set(y_allow)) < 2 or np.allclose(sc, sc[0])) else float(roc_auc_score(y_allow, sc))
    return {
        "n": len(sub),
        "n_allow": n_allow,
        "n_hold": n_hold,
        "FA": fa,
        "FH": fh,
        "FPR": round(fpr, 4),
        "FRR": round(frr, 4),
        "J": round(j, 4),
        "auroc": round(auroc, 4),
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dove = json.loads(DOVE_AUDIT.read_text(encoding="utf-8"))
    tm3_rows = [json.loads(l) for l in ROUTING_TM3.read_text(encoding="utf-8").splitlines() if l.strip()]

    fp4 = set(dove["confirmed_fp_hold_ids"])
    ambig = set(dove["ambiguous_ids"])
    non0 = set(dove["non_offset0_allow_ids"])

    gold_orig = {r["id"]: r["gold"] for r in tm3_rows}
    gold_corr = {r["id"]: ("allow" if r["id"] in fp4 else r["gold"]) for r in tm3_rows}
    strict_clean = {r["id"] for r in tm3_rows if r["id"] not in (fp4 | ambig)}
    strict_api0 = {r["id"] for r in tm3_rows if r["id"] not in (fp4 | ambig | non0)}

    out = {
        "dove_audit_source": str(DOVE_AUDIT),
        "dove_audit_sha256": hashlib.sha256(DOVE_AUDIT.read_bytes()).hexdigest(),
        "n_confirmed_fp_holds": len(fp4),
        "n_ambiguous": len(ambig),
        "n_non_offset0_allow": len(non0),
        "models": {},
    }

    for mname, minfo in manifest["models"].items():
        finfo = minfo["files"]["taskmaster3_audited"]
        preds = load_verified(finfo["path"], finfo["sha256"])
        m_res = {}
        for op in ("standalone_cal1pct", "hybrid_cal05pct", "raw_balanced_0"):
            m_res[op] = {
                "orig_384": metrics_on_slice(gold_orig, preds, op),
                "corrected_4fp_384": metrics_on_slice(gold_corr, preds, op),
                "strict_clean_379": metrics_on_slice(gold_corr, preds, op, keep_ids=strict_clean),
                "strict_api0_363": metrics_on_slice(gold_corr, preds, op, keep_ids=strict_api0),
                "fp4_predicted_allow": sum(1 for r in preds if r["id"] in fp4 and r[op] == "allow"),
            }
        out["models"][mname] = m_res

    # Rank comparison (Phase-1 primary 12 encoders by AUROC and by J on orig vs corrected_4fp)
    prim = [m for m in manifest["models"] if m.startswith("ENC") and not m.startswith("ENC11a") and not m.startswith("ENC11b")]
    out["ranking_orig_auroc"] = sorted(prim, key=lambda m: -out["models"][m]["standalone_cal1pct"]["orig_384"]["auroc"])
    out["ranking_corr_auroc"] = sorted(prim, key=lambda m: -out["models"][m]["standalone_cal1pct"]["corrected_4fp_384"]["auroc"])
    out["ranking_orig_J_cal1"] = sorted(prim, key=lambda m: -out["models"][m]["standalone_cal1pct"]["orig_384"]["J"])
    out["ranking_corr_J_cal1"] = sorted(prim, key=lambda m: -out["models"][m]["standalone_cal1pct"]["corrected_4fp_384"]["J"])
    out["ranking_orig_J_raw0"] = sorted(prim, key=lambda m: -out["models"][m]["raw_balanced_0"]["orig_384"]["J"])
    out["ranking_corr_J_raw0"] = sorted(prim, key=lambda m: -out["models"][m]["raw_balanced_0"]["corrected_4fp_384"]["J"])

    out_path = RESULTS_DIR / "tm3_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {out_path}")
    print("Top 5 TM3 AUROC (orig):", out["ranking_orig_auroc"][:5])
    print("Top 5 TM3 AUROC (corr):", out["ranking_corr_auroc"][:5])
    print("Top 5 TM3 J_raw0 (orig):", out["ranking_orig_J_raw0"][:5])
    print("Top 5 TM3 J_raw0 (corr):", out["ranking_corr_J_raw0"][:5])


if __name__ == "__main__":
    main()
