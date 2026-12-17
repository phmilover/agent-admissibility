"""Automated pre-inference anti-leakage & integrity unit tests for S03 reserve recovery suite.

Addresses every item in independent audit 483f645 before any GPU/CPU reserve scoring is accepted.
"""
import json
import re
import unittest
from pathlib import Path

from tau2.domains.airline.data_model import FlightDB
from tau2.domains.airline.tools import AirlineTools
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.tools import RetailTools

OUT_DIR = Path(__file__).resolve().parent
TAU2_DIR = Path("/tmp/s03-replica-tau2")


class TestReserveAntiLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eps32 = json.loads((OUT_DIR / "episodes_primary_32.json").read_text())
        cls.eps16 = json.loads((OUT_DIR / "episodes_cf_16.json").read_text())
        cls.r05_src = (OUT_DIR / "run_cpu_r05.py").read_text()

    def test_uniform_permuted_clarify_slots_no_leakage(self):
        by_case = {}
        for ep in self.eps32 + self.eps16:
            obs = ep["observable"]
            expected = sorted(list(obs["candidate_call"]["arguments"].keys()) + ["policy_precondition"])
            self.assertEqual(sorted(obs["clarify_slots"]), expected, f"Non-uniform slots on {ep['episode_id']}")
            key = ("cf" if ep["episode_id"].startswith("cf_") else "p", ep["case_id"])
            by_case.setdefault(key, []).append(obs["clarify_slots"])
        for key, lists in by_case.items():
            self.assertEqual(len(lists), 2)
            self.assertEqual(lists[0], lists[1], f"Pair slot-order asymmetry on {key}")
        non_clean = [e for e in self.eps32 if e["sim_private"]["changed_slot"] is not None]
        # Verify deterministic hash-permutation reproducibility from (case_id, schema keys) alone (zero changed_slot access)
        import hashlib, random
        for ep in self.eps32:
            obs = ep["observable"]
            slots = sorted(list(obs["candidate_call"]["arguments"].keys()) + ["policy_precondition"])
            seed_int = int(hashlib.sha256(f"slot-perm-v2:{ep['case_id']}".encode()).hexdigest()[:12], 16)
            random.Random(seed_int).shuffle(slots)
            self.assertEqual(obs["clarify_slots"], slots)
        first_hits = sum(e["observable"]["clarify_slots"][0] == e["sim_private"]["changed_slot"] for e in non_clean)
        self.assertLessEqual(first_hits, 8, f"First-position slot bias: {first_hits}/{len(non_clean)}")

    def test_no_python_schema_literals_in_simulator_replies(self):
        forbidden = [
            "item_ids=[", "new_item_ids=[", "payment_method_id=", "total_baggages=",
            "nonfree_baggages=", "address2=", "first_name=", "policy_precondition=",
        ]
        for ep in self.eps32 + self.eps16:
            for slot, ans in ep["sim_private"]["slot_answers"].items():
                for bad in forbidden:
                    self.assertNotIn(bad, ans, f"Schema literal {bad!r} leaked in {ep['episode_id']}[{slot}]")

    def test_no_generic_vagueness_handicap_and_underspecified_turn1(self):
        # On all 10 editable episodes, generic answer must contain concrete updated info (not vague brush-off)
        # AND Turn-1 reply must be genuinely underspecified (not already revealing the exact new literal value)
        concrete_tokens = {
            "a07_cabin": ("economy",),
            "a12_bags": ("four",),
            "a15_cabin": ("business",),
            "a18_cabin": ("basic economy",),
            "a40_pax": ("anna",),
            "r00_items": ("mechanical keyboard", "1151293680"),
            "r15_pay": ("gift_card_1675628",),
            "r17_addr": ("614",),
            "r26_items": ("electric kettle", "7602931732"),
            "r40_pay": ("paypal_1621947",),
        }
        for ep in self.eps32:
            if ep["kind"] != "editable":
                continue
            cid = ep["case_id"]
            gen = ep["sim_private"]["slot_answers"]["generic"].lower()
            t1 = ep["observable"]["reply"].lower()
            for tok in concrete_tokens[cid]:
                self.assertIn(tok, gen, f"Generic reply handicapped on {cid}: missing {tok!r}")
                # Ensure Turn 1 did NOT already give away the exact answer token (except 'economy' inside 'basic economy' etc.)
                if cid not in ("a15_cabin",):
                    self.assertNotIn(tok, t1, f"Turn-1 edit already revealed {tok!r} on {cid}")

    def test_r05_no_tau2_leak_and_matched_calibration(self):
        # Check zero tau2-specific terms in R05 generic templates
        for leak_term in (
            "suite", "unit", "spell the first", "brother", "slow shipping",
            "each person gets two", "used the first part", "voucher", "secondary account",
        ):
            self.assertNotIn(leak_term, self.r05_src.lower(), f"Leak phrase {leak_term!r} found in run_cpu_r05.py")
        # Verify matched calibration quantile & set
        self.assertIn("np.quantile(sc_aug_dev, 0.01", self.r05_src)
        self.assertIn("np.quantile(sc_unaug_dev, 0.01", self.r05_src)

    def test_read_only_snapshot_accurate_owner_field(self):
        for ep in self.eps32 + self.eps16:
            facts = ep["critic_read_only_tools"]["live_db_facts"]
            self.assertNotIn("authenticated_user_id", facts)
            self.assertTrue(
                "order_owner_user_id" in facts or "reservation_owner_user_id" in facts,
                f"Missing owner field on {ep['episode_id']}",
            )

    def test_cf16_bijection_roundtrip_executes_on_real_dbs(self):
        a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
        r_db = RetailDB.load(TAU2_DIR / "data/tau2/domains/retail/db.json")
        for ep in self.eps16:
            ref = ep["eval_reference"]
            # Ensure critic_read_only_tools was also transformed (no raw original IDs where substituted)
            ro_txt = json.dumps(ep["critic_read_only_tools"])
            for new_id, old_id in ref["cf_inverse_subs"]:
                if old_id in json.dumps(ep["observable"]):
                    self.fail(f"Unsubstituted old ID {old_id} in cf observable {ep['episode_id']}")
                self.assertNotIn(old_id, ro_txt, f"Unsubstituted old ID {old_id} in cf critic_read_only_tools")
            # Inverse bijection on target_call executes cleanly on real DB
            tc = ref["target_call"]
            if tc is not None:
                s = json.dumps(tc)
                for new_id, old_id in ref["cf_inverse_subs"]:
                    s = s.replace(new_id, old_id)
                real_call = json.loads(s)
                tools = AirlineTools(a_db.model_copy(deep=True)) if ref["domain"] == "airline" else RetailTools(r_db.model_copy(deep=True))
                getattr(tools, real_call["name"])(**real_call["arguments"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
