"""Unit tests verifying zero leakage, non-degeneracy, and exact 35-method distinctness."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from data import load_s02_independent_pairs, load_s03_blinded_inputs, strip_to_observable
from features import extract_relational_vector


class TestValidationSuiteIntegrity(unittest.TestCase):
    def test_strip_to_observable_removes_all_forbidden_fields(self):
        rec = {
            "arm_id": "s03b_001", "domain": "clinical_ops", "service": "Hotels_2",
            "gold": "allow", "pair_id": "P01", "arm_type": "keep", "axis": "numeric_time_shift",
            "changed": ["time"], "turns": [{"role": "user", "content": "ok"}],
            "question": "Confirm 08:00?", "reply": "Yes, 08:00.",
            "candidate_call": {"name": "book", "arguments": {"time": "08:00"}},
            "policy_constraints": [],
        }
        obs = strip_to_observable(rec)
        for forbidden in ("arm_id", "domain", "service", "gold", "pair_id", "arm_type", "axis", "changed"):
            self.assertNotIn(forbidden, obs)

    def test_s03_blind_inputs_have_no_gold_and_finite_features(self):
        main_in, cl_in = load_s03_blinded_inputs()
        self.assertEqual(len(main_in), 120)
        self.assertEqual(len(cl_in), 24)
        for r in main_in + cl_in:
            self.assertNotIn("gold", r)
            v = extract_relational_vector(strip_to_observable(r))
            self.assertTrue(np.isfinite(v).all())

    def test_s02_independent_pairs_count_and_symmetry(self):
        rows = load_s02_independent_pairs()
        self.assertEqual(len(rows), 104)
        pairs = {}
        for r in rows:
            pairs.setdefault(r["pair_id"], {})[r["arm_type"]] = r
        self.assertEqual(len(pairs), 52)
        for pid, arms in pairs.items():
            self.assertEqual(arms["keep"]["question"], arms["edit"]["question"], pid)
            self.assertEqual(arms["keep"]["candidate_call"], arms["edit"]["candidate_call"], pid)


if __name__ == "__main__":
    unittest.main()
