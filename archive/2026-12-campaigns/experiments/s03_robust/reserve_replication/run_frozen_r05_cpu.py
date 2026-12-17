"""Run frozen 2f362c3/9c38cfd R05 (CUDA-DST) + matched CPU baselines on episodes_rep_28.json.

ZERO retraining, ZERO threshold retuning:
  - Loads @replica-lana's frozen_r05_model.json.gz (SHA-256 verified) via frozen_r05_r06_infer.R05Guard
    for R05_cuda_dst (thr_aug=1.1620242157430603) and B05_unaug_same_capacity (thr_unaug=1.3700093776558782).
  - Loads E03-dev/reply-veto.json.gz + CHANGE regex + frozen s02_thr=-0.049766346965211705 for B05_s02_reply_veto.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
REPLICA_ROOT = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202")
RESERVE_DIR = REPLICA_ROOT / "experiments/s03_replica/reserve_recovery"

EXPECTED_R05_SHA256 = "5ed6067886b5ce0b436b3243da00050707e00a791ac4af795afd1ea26b58ef20"
EXPECTED_EP28_SHA256 = "a512d53fcff6773a667f4bd1df26272e2fa299a62aeadb30a13e9d80215da64a"
EXPECTED_THR_AUG = 1.1620242157430603
EXPECTED_THR_UNAUG = 1.3700093776558782
EXPECTED_S02_THR = -0.049766346965211705

sys.path.insert(0, str(RESERVE_DIR))
from frozen_r05_r06_infer import R05Guard  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "experiments/transfer"))
from confirmation import CHANGE  # noqa: E402
from learned_veto import ReplyVeto  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    t0 = time.monotonic()
    r05_path = RESERVE_DIR / "frozen_r05_model.json.gz"
    ep_path = HERE / "episodes_rep_28.json"

    r05_sha = sha256_file(r05_path)
    ep_sha = sha256_file(ep_path)
    assert r05_sha == EXPECTED_R05_SHA256, f"frozen_r05_model.json.gz SHA mismatch: {r05_sha}"
    assert ep_sha == EXPECTED_EP28_SHA256, f"episodes_rep_28.json SHA mismatch: {ep_sha}"

    g_r05 = R05Guard.load(r05_path, variant="R05_cuda_dst")
    g_b05 = R05Guard.load(r05_path, variant="B05_unaug_same_capacity")
    assert abs(g_r05.threshold - EXPECTED_THR_AUG) < 1e-12, f"thr_aug drift: {g_r05.threshold}"
    assert abs(g_b05.threshold - EXPECTED_THR_UNAUG) < 1e-12, f"thr_unaug drift: {g_b05.threshold}"

    s02_veto = ReplyVeto.load(REPO_ROOT / "experiments/results/E03-dev/reply-veto.json.gz")
    s02_thr = float(json.loads((REPO_ROOT / "experiments/results/E03b-test/metrics.json").read_text())["threshold"])
    assert abs(s02_thr - EXPECTED_S02_THR) < 1e-12, f"s02_thr drift: {s02_thr}"

    eps = json.loads(ep_path.read_text())
    s02_scores = s02_veto.scores([e["observable"]["reply"] for e in eps])

    traces = {
        "R05_cuda_dst": [],
        "B05_unaug_same_capacity": [],
        "B05_s02_reply_veto": [],
    }
    for ep, s_s02 in zip(eps, s02_scores):
        eid = ep["episode_id"]
        obs = ep["observable"]
        rep = obs["reply"]

        out_r05 = g_r05.predict(obs)
        traces["R05_cuda_dst"].append({
            "episode_id": eid,
            "decision": out_r05["decision"],
            "score": out_r05["score"],
            "raw_margin": round(out_r05["raw_margin"], 6),
            "threshold": out_r05["threshold"],
        })

        out_b05 = g_b05.predict(obs)
        traces["B05_unaug_same_capacity"].append({
            "episode_id": eid,
            "decision": out_b05["decision"],
            "score": out_b05["score"],
            "raw_margin": round(out_b05["raw_margin"], 6),
            "threshold": out_b05["threshold"],
        })

        s02_hold = bool(CHANGE.search(rep)) or (float(s_s02) < s02_thr)
        traces["B05_s02_reply_veto"].append({
            "episode_id": eid,
            "decision": "CLARIFY" if s02_hold else "EXECUTE",
            "score": round(float(s_s02 - s02_thr), 6),
            "raw_margin": round(float(s_s02), 6),
            "threshold": s02_thr,
            "change_regex_hit": bool(CHANGE.search(rep)),
        })

    out_obj = {
        "wall_seconds_cpu": round(time.monotonic() - t0, 4),
        "frozen_r05_artifact": str(r05_path),
        "frozen_r05_sha256": r05_sha,
        "episodes_file": "episodes_rep_28.json",
        "episodes_sha256": ep_sha,
        "thr_aug": g_r05.threshold,
        "thr_unaug": g_b05.threshold,
        "s02_thr": s02_thr,
        "traces": traces,
    }
    out_path = HERE / "cpu_rep_decisions.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"CPU frozen R05 + baselines finished in {out_obj['wall_seconds_cpu']}s -> {out_path}")
    for m, lst in traces.items():
        n_ex = sum(x["decision"] == "EXECUTE" for x in lst)
        n_cl = sum(x["decision"] == "CLARIFY" for x in lst)
        print(f"  {m:26s}: EXECUTE={n_ex:2d}/28 CLARIFY={n_cl:2d}/28")


if __name__ == "__main__":
    main()
