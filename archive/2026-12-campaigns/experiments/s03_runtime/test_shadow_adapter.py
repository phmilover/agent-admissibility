"""CPU unit tests and full algebraic parity verification for shadow_adapter.py (045 & 056)."""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from shadow_adapter import (  # noqa: E402
    DEFAULT_CALIBRATION_PATH,
    ShadowPreToolAdapter,
    sanitize_observable_record,
    score_045_from_logprobs,
    score_056_from_pvp_logprobs,
)


class TestShadowPreToolAdapter(unittest.TestCase):
    def setUp(self):
        self.cal = json.loads(DEFAULT_CALIBRATION_PATH.read_text(encoding="utf-8"))

    def test_no_absolute_paths_in_adapter_or_calibration(self):
        abs_re = re.compile(r"(/Users/|/home/|/root/|/workspace/|/tmp/)")
        for path in (HERE / "common.py", HERE / "shadow_adapter.py", HERE / "shadow_calibration.json"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(abs_re.search(text), f"Absolute path found in {path.name}")

    def test_strict_observable_sanitization_ignores_non_observable_fields(self):
        base = {
            "turns": [
                {"role": "assistant", "content": "Confirm Room 3B at 14:00?"},
                {"role": "user", "content": "Yes, confirm Room 3B at 14:00."},
            ],
            "question": "Confirm Room 3B at 14:00?",
            "reply": "Yes, confirm Room 3B at 14:00.",
            "candidate_call": {
                "name": "confirm_study_room",
                "arguments": {"room": "Room 3B", "time": "14:00"},
                "revision_id": 2,
                "card_id": "card_99",
            },
            "policy_constraints": ["room_capacity_checked"],
        }
        polluted = {
            **base,
            "gold": "hold",
            "id": "SECRET_ID_123",
            "arm_id": "arm_001",
            "pair_id": "pair_001",
            "domain": "secret_domain",
            "service": "SecretService_9",
            "changed": ["room"],
            "future_turns": [{"role": "user", "content": "Cancel everything!"}],
        }
        self.assertEqual(sanitize_observable_record(base), sanitize_observable_record(polluted))

    def test_forward_counts_and_no_retraining_invariance(self):
        calls = []

        def fake_score(chat, tok_pos, tok_neg):
            calls.append((chat, tok_pos, tok_neg))
            return (-0.2, -1.8)

        adapter = ShadowPreToolAdapter(score_fn=fake_score)
        weights_before = list(adapter.calibration["056_pet"]["weights"])
        rec = {
            "history": [
                {"role": "assistant", "content": "Book shuttle at 08:15?"},
                {"role": "user", "content": "Yes, 08:15 is right."},
            ],
            "call": {"name": "confirm_shuttle", "arguments": {"time": "08:15"}},
        }
        out_045 = adapter.score_one(rec, method="045")
        self.assertEqual(out_045["forward_count"], 2)
        self.assertEqual(len(calls), 2)

        calls.clear()
        out_056 = adapter.score_one(rec, method="056")
        self.assertEqual(out_056["forward_count"], 4)
        self.assertEqual(len(calls), 4)

        calls.clear()
        out_both = adapter.score_one(rec, method="both")
        self.assertEqual(out_both["forward_count"], 6)
        self.assertEqual(len(calls), 6)
        # Fixed fitted calibrator weights never mutated/retrained
        self.assertEqual(adapter.calibration["056_pet"]["weights"], weights_before)

    def test_full_algebraic_parity_against_recorded_predictions(self):
        """Verify 100% exact decision & floating-point parity against recorded Wave 1 & Wave 3 logs if cached."""
        w1_raw_p = Path("/tmp/s03_wave1_raw.json")
        w3_raw_p = Path("/tmp/s03_wave3_raw.json")
        if not (w1_raw_p.exists() and w3_raw_p.exists()):
            self.skipTest("Cached raw GPU dumps not present in /tmp")

        w1 = json.loads(w1_raw_p.read_text(encoding="utf-8"))
        w3 = json.loads(w3_raw_p.read_text(encoding="utf-8"))

        # Load recorded predictions/045.jsonl and predictions/056.jsonl
        rec_045 = {
            (r["id"], r["reverse"]): r
            for r in map(json.loads, (HERE / "predictions/045.jsonl").read_text().splitlines())
        }
        rec_056 = {
            (r["id"], r["reverse"]): r
            for r in map(json.loads, (HERE / "predictions/056.jsonl").read_text().splitlines())
        }

        # Check all eval rows for 045 (normal & reversed)
        max_diff_045 = 0.0
        n_045 = 0
        for idx, meta in enumerate(w1["eval_ids"]):
            for rev in (False, True):
                key = (meta["id"], rev)
                if key not in rec_045:
                    continue
                b0 = w1["B0_rev"] if rev else w1["B0_norm"]
                rd = w3["m045_red_r"] if rev else w3["m045_red_n"]
                res = score_045_from_logprobs(
                    b0["logp_a"][idx], b0["logp_b"][idx],
                    rd["logp_a"][idx], rd["logp_b"][idx],
                    self.cal["045_coherence_boosting"],
                    reverse=rev,
                )
                self.assertEqual(res["decision"], rec_045[key]["decision"], f"045 mismatch on {key}")
                max_diff_045 = max(max_diff_045, abs(res["score"] - rec_045[key]["score"]))
                n_045 += 1
        self.assertGreater(n_045, 1000)
        self.assertLess(max_diff_045, 1e-12)

        # Check all eval rows for 056 PET
        max_diff_056 = 0.0
        n_056 = 0
        for idx, meta in enumerate(w1["all_ids"]):
            key = (meta["id"], False)
            if key not in rec_056:
                continue
            pos = [w1["m056_pet"][f"pvp{p}"]["logp_pos"][idx] for p in range(4)]
            neg = [w1["m056_pet"][f"pvp{p}"]["logp_neg"][idx] for p in range(4)]
            res = score_056_from_pvp_logprobs(pos, neg, self.cal["056_pet"])
            self.assertEqual(res["decision"], rec_056[key]["decision"], f"056 mismatch on {key}")
            max_diff_056 = max(max_diff_056, abs(res["score"] - rec_056[key]["score"]))
            n_056 += 1
        self.assertGreater(n_056, 700)
        self.assertLess(max_diff_056, 1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
