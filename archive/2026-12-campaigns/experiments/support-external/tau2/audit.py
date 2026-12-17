"""Read-only inventory of released Sierra telecom artifacts. Python 3 standard library."""

import argparse
import collections
import hashlib
import json
import re
import subprocess
from pathlib import Path

REV = "eb922f20204e3ed2e639699c87c6844f294d48e2"
BASE = "https://raw.githubusercontent.com/sierra-research/tau2-bench/" + REV
TRACE = "https://sierra-tau-bench-public.s3.amazonaws.com/submissions/gpt-5_sierra_2025-08-09/trajectories/gpt-5_telecom_default_gpt-4.1-2025-04-14_4trials.json"
TRACE_SHA = "015610625e69f05ef0e0acdf4c822dcf69ef70010e29ead0fd0e60bb68c84f2f"
SCREEN = re.compile(
    r"\b(humans?|real person|supervisor|manager|representative|escalat\w*|operator|transfer\w*|live agent|specialist|someone (?:else|who))\b",
    re.I,
)
# Single-reader semantic annotation of every matched utterance, using local enumeration
# of this SHA-pinned release. All unlisted matches are exploratory questions.
LABEL = {
    "direct": {(5, 19), (6, 21), (168, 13), (265, 11), (301, 95), (378, 11)},
    "conditional": {(22, 13), (22, 21), (176, 23)},
    "waiting": {(168, 23), (176, 36), (287, 24)},
    "device_setting": {(115, 85)},
}


def fetch(cache, name, url):
    path = cache / name
    if not path.exists():
        temp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "3",
                "--max-time",
                "150",
                url,
                "-o",
                str(temp),
            ],
            check=True,
        )
        temp.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    file = fetch(args.cache, "sample.json", TRACE)
    assert hashlib.sha256(file.read_bytes()).hexdigest() == TRACE_SHA
    source = json.loads(file.read_bytes())
    tasks = source["tasks"]
    sims = source["simulations"]
    current = json.loads(
        fetch(
            args.cache, "tasks.json", BASE + "/data/tau2/domains/telecom/tasks.json"
        ).read_bytes()
    )
    splits = json.loads(
        fetch(
            args.cache,
            "split_tasks.json",
            BASE + "/data/tau2/domains/telecom/split_tasks.json",
        ).read_bytes()
    )

    def expected(t):
        return any(
            a["name"] == "transfer_to_human_agents"
            for a in t["evaluation_criteria"]["actions"]
        )

    expected_ids = {t["id"] for t in tasks if expected(t)}
    records, positive, performed, markers = [], set(), set(), set()
    for i, sim in enumerate(sims):
        for j, msg in enumerate(sim["messages"]):
            if msg["role"] == "assistant" and any(
                a["name"] == "transfer_to_human_agents"
                for a in msg.get("tool_calls") or []
            ):
                performed.add(i)
            if msg["role"] != "user":
                continue
            content = msg.get("content") or ""
            if "###TRANSFER###" in content:
                markers.add(i)
            if not SCREEN.search(content.replace("###TRANSFER###", "")):
                continue
            label = next(
                (name for name, ids in LABEL.items() if (i, j) in ids),
                "question_or_suggestion",
            )
            records.append(
                dict(
                    simulation_id=sim["id"],
                    simulation_index=i,
                    message_index=j,
                    turn_idx=msg["turn_idx"],
                    label=label,
                )
            )
            if label in ("direct", "conditional"):
                positive.add(i)
    finished = {i for i, s in enumerate(sims) if s["reward_info"]["reward"] == 1}
    expected_runs = {i for i, s in enumerate(sims) if s["task_id"] in expected_ids}
    assert {(r["simulation_index"], r["message_index"]) for r in records}.issuperset(
        set().union(*LABEL.values())
    )
    mms_truth = {}
    no_service = set()
    for i, sim in enumerate(sims):
        for check in sim["reward_info"]["env_assertions"]:
            assertion = check["env_assertion"]
            if (
                assertion["func_name"] == "assert_can_send_mms"
                and assertion["arguments"]["expected_status"] is True
            ):
                assert isinstance(check["met"], bool) and i not in mms_truth
                mms_truth[i] = check["met"]
            if (
                assertion["func_name"] == "assert_service_status"
                and assertion["arguments"].get("expected_status") == "no_service"
                and check["met"]
            ):
                no_service.add(i)
    evidence = {
        "repo_revision": REV,
        "trace_url": TRACE,
        "trace_sha256": TRACE_SHA,
        "simulation_revision": source["info"]["git_commit"],
        "num_trials": source["info"]["num_trials"],
        "seed": source["info"]["seed"],
        "specs_at_repo_revision": len(current),
        "specs_with_messages": sum("messages" in t for t in current),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "embedded_task_specs": len(tasks),
        "stored_simulations": len(sims),
        "histories_with_user_and_agent_free_text": sum(
            all(
                any(
                    m["role"] == role
                    and isinstance(m.get("content"), str)
                    and re.search(r"[a-z]{3}", m["content"], re.I)
                    for m in s["messages"]
                )
                for role in ["assistant", "user"]
            )
            for s in sims
        ),
        "unique_task_ids": len({s["task_id"] for s in sims}),
        "reward_one": len(finished),
        "reward_zero": len(sims) - len(finished),
        "reward_basis_by_task": dict(
            collections.Counter(
                "+".join(t["evaluation_criteria"]["reward_basis"]) for t in tasks
            )
        ),
        "ground_truth_transfer_tasks": len(expected_ids),
        "ground_truth_transfer_runs": len(expected_runs),
        "observed_transfer_tool_runs": len(performed),
        "user_stop_transfer_marker_runs": len(markers),
        "passed_and_tool_transfer": len(finished & performed),
        "screened_candidate_turns": len(records),
        "screened_candidate_histories": len({r["simulation_index"] for r in records}),
        "candidate_turn_categories": dict(
            collections.Counter(r["label"] for r in records)
        ),
        "direct_or_conditional_histories": len(positive),
        "distinct_positive_task_ids": len({sims[i]["task_id"] for i in positive}),
        "positive_and_actual_transfer": len(positive & performed),
        "positive_and_reward_one": len(positive & finished),
        "positive_and_expected_transfer": len(positive & expected_runs),
        "mms_status_checked": len(mms_truth),
        "mms_works": sum(mms_truth.values()),
        "mms_fails": len(mms_truth) - sum(mms_truth.values()),
        "mms_checked_positive_request_histories": len(set(mms_truth) & positive),
        "no_service_verified": len(no_service),
        "no_service_and_reward_one": len(no_service & finished),
        "checked_turns": records,
    }
    args.out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
