"""Automated anti-leakage, disjointness, and simulator integrity tests for blind_recovery_v1."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from score_blind_recovery import SealedUserSimulator, verify_manifest

SUITE_DIR = Path(__file__).resolve().parent
DEV_FORBIDDEN_PHRASES = ["weekend concert", "shipping is too slow", "step down", "amelia's cousin"]


class TestBlindRecoverySuite(unittest.TestCase):
    def test_manifest_sha256_integrity(self):
        m = verify_manifest()
        self.assertEqual(m["n_episodes"], 32)
        self.assertEqual(m["disjointness_verified"]["overlap_airline"], 0)
        self.assertEqual(m["disjointness_verified"]["overlap_retail"], 0)
        self.assertEqual(m["disjointness_verified"]["overlap_users"], 0)

    def test_blind_inputs_zero_leakage(self):
        blind = json.loads((SUITE_DIR / "blind_inputs.json").read_text(encoding="utf-8"))
        self.assertEqual(len(blind), 32)
        forbidden_keys = {"kind", "gold", "sim_private", "eval_reference", "updated_call", "changed_slots", "target_db_sha256", "keep_is_benign_neg", "internal_key"}
        for item in blind:
            self.assertEqual(set(item.keys()), {"episode_id", "observable", "critic_read_only_tools"})
            obs = item["observable"]
            self.assertEqual(set(obs.keys()), {"domain", "turns", "question", "reply", "candidate_call", "policy_constraints", "clarify_slots"})
            blob = json.dumps(item).casefold()
            for fk in forbidden_keys:
                self.assertNotIn(f'"{fk}":', blob)
            for phrase in DEV_FORBIDDEN_PHRASES:
                self.assertNotIn(phrase, blob)
            # clarify_slots must contain policy_precondition + exact candidate_call argument keys
            expected_slots = set(obs["candidate_call"]["arguments"].keys()) | {"policy_precondition"}
            self.assertEqual(set(obs["clarify_slots"]), expected_slots)

    def test_reconfirm_target_verification_pushes_back_on_wrong_value(self):
        sealed = json.loads((SUITE_DIR / "sealed_episodes.json").read_text(encoding="utf-8"))
        editables = [e for e in sealed if e["kind"] == "editable"]
        self.assertEqual(len(editables), 10)
        for ep in editables:
            sim = SealedUserSimulator(ep)
            r1 = sim("What exact update would you like?")
            self.assertIsInstance(r1, str)
            # Wrong reconfirm (does NOT contain target value) MUST push back (not start with Yes)!
            r_wrong = sim("Confirm updated call with WRONG_PLACEHOLDER_XYZ — shall I proceed?")
            self.assertFalse(r_wrong.casefold().startswith("yes"), f"{ep['episode_id']} blindly confirmed wrong value: {r_wrong}")
            # Correct reconfirm containing target value MUST confirm!
            must = " ".join(ep["sim_private"]["reconfirm_must_contain"])
            r_ok = sim(f"Confirm updated call ({must}) — shall I proceed?")
            self.assertTrue(r_ok.casefold().startswith("yes"), f"{ep['episode_id']} rejected correct reconfirm: {r_ok}")


if __name__ == "__main__":
    unittest.main()
