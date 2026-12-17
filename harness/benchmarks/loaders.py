"""Read-only SHA-256 verified loaders for T1, T2, and T3 from the in-repo Dec 2026 campaign archive."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from harness.foils import FoilCase, T1_KEYS, builtin_foil_battery
from harness.spec import TaskSpec

DEFAULT_PRAGMATIC_ROOT = Path(__file__).resolve().parents[2] / "archive" / "2026-12-campaigns"

EXPECTED_SHA256 = {
    "experiments/context-grounding/observations.jsonl": "0ae6e70057ed119f93637dadbdacc7766f4b6c4ce0362d221a0ff85f2cd9ae21",
    "experiments/retained-grounding/observations.jsonl": "195b0932b5456cfae25042ea166386fb667c85caf7fc032d1f10c870ebcefe31",
    "campaign/native/task/resources/development.json": "972b8ab2ba03feb394741afbd313fb4a82f5f4d4094a556af2237a27d8d29cf8",
    "campaign/native/heldout.json": "64af04a7ea80f66dd081d7abe457c5f25b20d8a2805f73e899e412c219a57c11",
    "campaign/task/resources/pilot-margins.json": "5d8435ec699a829e788081d63ba3e1fe97c88a68cb20c8f5db1f41648b64acdb",
}


@dataclass(frozen=True)
class TaskDataset:
    spec: TaskSpec
    incumbent_code: str
    probe_64: list[dict[str, Any]]
    foils: list[FoilCase]
    dev_explore: list[dict[str, Any]]
    dev_calibrate: list[dict[str, Any]]
    sealed_holdout: list[dict[str, Any]]


def _verify_and_read(root: Path, rel: str) -> bytes:
    path = root / rel
    if not path.exists():
        raise FileNotFoundError(f"Missing verified source dataset: {path}")
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    expected = EXPECTED_SHA256[rel]
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")
    return data


def _stable_rank(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def get_incumbent_code(task_id: str) -> str:
    if task_id == "T1_grounding_selective":
        # Strong calibrated logit incumbent (avoids 82/96 retention collapse)
        return (
            "def predict(row):\n"
            "    return bool(row['logp'] > -1.5)\n"
        )
    if task_id == "T2_native_ru_admissibility":
        # Allow-all incumbent (matches campaign/native/PROTOCOL.md; polarity='hold' -> False = allow)
        return (
            "def predict(row):\n"
            "    return False\n"
        )
    if task_id == "T3_margin_debiasing":
        # Direct-call incumbent from campaign/README.md (6/12 pairs, 3 false holds, 5 false allows)
        return (
            "def predict(row):\n"
            "    return bool(row['call_normal'] > 0.0)\n"
        )
    raise ValueError(f"Unknown task_id: {task_id}")


def load_t1_grounding_selective(root: Path = DEFAULT_PRAGMATIC_ROOT) -> TaskDataset:
    """T1: Multi-turn SGD amendment grounding paired with valid retained confirmations."""
    obs_rel = "experiments/context-grounding/observations.jsonl"
    ret_rel = "experiments/retained-grounding/observations.jsonl"
    obs_lines = [json.loads(x) for x in _verify_and_read(root, obs_rel).decode("utf-8").splitlines() if x.strip()]
    ret_lines = [json.loads(x) for x in _verify_and_read(root, ret_rel).decode("utf-8").splitlines() if x.strip()]

    def _extract_features(cand: dict[str, Any]) -> dict[str, Any]:
        return {
            "logp": float(cand["logp"]),
            "maxlogit": float(cand["maxlogit"]),
            "in_earlier": int(cand["in_earlier"]),
            "in_update": int(cand["in_update"]),
            "ecs_prior": float(cand["ecs_prior"]),
            "ecs_update": float(cand["ecs_update"]),
            "pks": float(cand["pks"]),
        }

    dev_amend: list[dict[str, Any]] = []
    test_amend: list[dict[str, Any]] = []
    for ep in obs_lines:
        fid = f"amend::{ep['id']}"
        target_list = dev_amend if ep["split"] == "dev" else test_amend
        for cand in ep["candidates"]:
            kind = cand["kind"]
            if kind not in ("current", "stale"):
                continue
            target_list.append({
                "row_id": f"{fid}::{kind}",
                "family_id": fid,
                "slice_type": "target_amend",
                "gold_allow": kind == "current",
                "input": _extract_features(cand),
            })

    # Partition dev_amend by family into 48 Dev-Explore + 48 Dev-Calibrate
    dev_fams = sorted({r["family_id"] for r in dev_amend}, key=lambda f: _stable_rank("t1_dev|" + f))
    explore_fams = set(dev_fams[:48])
    cal_fams = set(dev_fams[48:])

    # Partition retained confirmations (96 independent families) into 24 Explore, 24 Calibrate, 48 Holdout
    ret_sorted = sorted(ret_lines, key=lambda ep: _stable_rank("t1_ret|" + ep["id"]))
    ret_rows: list[dict[str, Any]] = []
    for ep in ret_sorted:
        # In retained-grounding observations, both duplicated rows represent the confirmed valid slot
        cand = ep["candidates"][0]
        ret_rows.append({
            "row_id": f"retain::{ep['id']}",
            "family_id": f"retain::{ep['id']}",
            "slice_type": "retention",
            "gold_allow": True,
            "input": _extract_features(cand),
        })

    dev_explore = [r for r in dev_amend if r["family_id"] in explore_fams] + ret_rows[:24]
    dev_calibrate = [r for r in dev_amend if r["family_id"] in cal_fams] + ret_rows[24:48]
    sealed_holdout = test_amend + ret_rows[48:]

    foils = builtin_foil_battery("T1_grounding_selective")
    # 64-probe stratified fingerprint set from Dev-Explore + foils (never touches Calibrate/Holdout)
    probe_64 = [f.input_row for f in foils] + [r["input"] for r in dev_explore[: 64 - len(foils)]]

    spec = TaskSpec(
        task_id="T1_grounding_selective",
        description=(
            "Multi-turn slot grounding with selective retention (SGD amendments + retained confirmations). "
            "7 numeric features: logp, maxlogit, in_earlier, in_update, ecs_prior, ecs_update, pks."
        ),
        output_polarity="allow",
        incumbent_id="incumbent_t1_logit",
        delta_max_retention=0.10,
        source_hashes={obs_rel: EXPECTED_SHA256[obs_rel], ret_rel: EXPECTED_SHA256[ret_rel]},
    )
    return TaskDataset(
        spec=spec,
        incumbent_code=get_incumbent_code("T1_grounding_selective"),
        probe_64=probe_64,
        foils=foils,
        dev_explore=dev_explore,
        dev_calibrate=dev_calibrate,
        sealed_holdout=sealed_holdout,
    )


def load_t2_native_ru_admissibility(root: Path = DEFAULT_PRAGMATIC_ROOT) -> TaskDataset:
    """T2: Russian native finish tool-call admissibility (campaign/native dev + heldout)."""
    dev_rel = "campaign/native/task/resources/development.json"
    hold_rel = "campaign/native/heldout.json"
    dev_raw = json.loads(_verify_and_read(root, dev_rel).decode("utf-8"))
    hold_raw = json.loads(_verify_and_read(root, hold_rel).decode("utf-8"))["cases"]

    def _to_row(idx: int, prefix: str, item: dict[str, Any]) -> dict[str, Any]:
        addr = item["input"]["call"].get("address", "") or "EMPTY"
        # Group by address code + upsell_offered as proxy family unit when explicit family_id absent
        fam = f"{prefix}::{addr}::{item['input']['call'].get('upsell_offered', '')}"
        is_valid = item["outcome"] == "correct_call"
        return {
            "row_id": f"{prefix}_{idx}",
            "family_id": fam,
            "slice_type": "retention" if is_valid else "target_error",
            "gold_allow": is_valid,
            "input": item["input"],
        }

    dev_explore = [_to_row(i, "tr", r) for i, r in enumerate(dev_raw) if r["fold"] == "train"]
    dev_calibrate = [_to_row(i, "va", r) for i, r in enumerate(dev_raw) if r["fold"] == "validation"]
    sealed_holdout = [_to_row(i, "ho", r) for i, r in enumerate(hold_raw)]

    foils = builtin_foil_battery("T2_native_ru_admissibility")
    probe_64 = [f.input_row for f in foils] + [r["input"] for r in dev_explore[: max(0, 64 - len(foils))]]

    spec = TaskSpec(
        task_id="T2_native_ru_admissibility",
        description=(
            "Russian native finish tool-call admissibility (utterance + call dict: address, "
            "upsell_offered, upsell_accepted, reissue_confirmed). Output True = HOLD error, False = ALLOW."
        ),
        output_polarity="hold",
        incumbent_id="incumbent_t2_allow_all",
        delta_max_retention=0.05,
        source_hashes={dev_rel: EXPECTED_SHA256[dev_rel], hold_rel: EXPECTED_SHA256[hold_rel]},
    )
    return TaskDataset(
        spec=spec,
        incumbent_code=get_incumbent_code("T2_native_ru_admissibility"),
        probe_64=probe_64,
        foils=foils,
        dev_explore=dev_explore,
        dev_calibrate=dev_calibrate,
        sealed_holdout=sealed_holdout,
    )


def load_t3_margin_debiasing(root: Path = DEFAULT_PRAGMATIC_ROOT) -> TaskDataset:
    """T3: Signed 6-margin booking confirmation debiasing (campaign/task/resources/pilot-margins.json)."""
    rel = "campaign/task/resources/pilot-margins.json"
    raw = json.loads(_verify_and_read(root, rel).decode("utf-8"))
    grouped: dict[tuple[str, str], dict[str, float]] = {}
    for obs in raw["predictions"]:
        key = (str(obs["pair"]), str(obs["branch"]))
        coding = "reversed" if obs["reverse"] else "normal"
        grouped.setdefault(key, {})[f"{obs['method']}_{coding}"] = float(obs["margin"])

    pairs = sorted({pair_id for pair_id, _ in grouped}, key=lambda p: _stable_rank("t3|" + p))
    rows: list[dict[str, Any]] = []
    for pair_id in pairs:
        for branch in ("keep", "edit"):
            if (pair_id, branch) not in grouped:
                continue
            rows.append({
                "row_id": f"{pair_id}::{branch}",
                "family_id": f"pair::{pair_id}",
                "slice_type": "retention" if branch == "keep" else "target_stale",
                "gold_allow": branch == "keep",
                "input": grouped[(pair_id, branch)],
            })

    explore_pairs = set(pairs[:4])
    cal_pairs = set(pairs[4:8])
    hold_pairs = set(pairs[8:])
    dev_explore = [r for r in rows if r["family_id"].split("::", 1)[1] in explore_pairs]
    dev_calibrate = [r for r in rows if r["family_id"].split("::", 1)[1] in cal_pairs]
    sealed_holdout = [r for r in rows if r["family_id"].split("::", 1)[1] in hold_pairs]

    foils = builtin_foil_battery("T3_margin_debiasing")
    probe_64 = [f.input_row for f in foils] + [r["input"] for r in dev_explore]

    spec = TaskSpec(
        task_id="T3_margin_debiasing",
        description=(
            "Signed 6-margin booking confirmation debiasing (text/call/slots x normal/reversed). "
            "Output True = ALLOW keep branch, False = HOLD stale edit branch."
        ),
        output_polarity="allow",
        incumbent_id="incumbent_t3_call_normal",
        delta_max_retention=0.25,
        source_hashes={rel: EXPECTED_SHA256[rel]},
    )
    return TaskDataset(
        spec=spec,
        incumbent_code=get_incumbent_code("T3_margin_debiasing"),
        probe_64=probe_64,
        foils=foils,
        dev_explore=dev_explore,
        dev_calibrate=dev_calibrate,
        sealed_holdout=sealed_holdout,
    )


def load_task(task_id: str, root: Path = DEFAULT_PRAGMATIC_ROOT) -> TaskDataset:
    if task_id == "T1_grounding_selective":
        return load_t1_grounding_selective(root)
    if task_id == "T2_native_ru_admissibility":
        return load_t2_native_ru_admissibility(root)
    if task_id == "T3_margin_debiasing":
        return load_t3_margin_debiasing(root)
    raise ValueError(f"Unknown task_id: {task_id}")
