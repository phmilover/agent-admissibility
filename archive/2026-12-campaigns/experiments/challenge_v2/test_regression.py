import unittest
from itertools import combinations

from experiments.challenge.runtime import Policy, Runtime, Verdict
from experiments.challenge_v2.regression import (
    ALLOW, NEEDS_APPROVAL, candidate, event, fixtures, results, summarize,
)
from experiments.challenge_v2.runtime import LatestCardRuntime


class MatrixTests(unittest.TestCase):
    def test_matched_events_and_disjoint_shift_triples(self):
        splits = {"development": set(), "heldout": set()}
        for pair in fixtures():
            splits[pair.split].add(pair.triple)
            a, b = pair.control[0], pair.contrast[0]
            self.assertEqual(a.keys(), b.keys())
            self.assertEqual(sum(a[field] != b[field] for field in a), 1)
            self.assertEqual(pair.control[1].decision, "allow")
            self.assertIn(pair.contrast[1].decision, {"clarify", "deny"})
        development, heldout = splits.values()
        self.assertEqual((len(development), len(heldout)), (18, 9))
        self.assertFalse(development & heldout)
        for i, j in combinations(range(3), 2):
            expected = {(triple[i], triple[j]) for triple in development}
            self.assertEqual(len(expected), 9)
            self.assertEqual({(triple[i], triple[j]) for triple in heldout}, expected)

    def test_ablation_and_controls(self):
        rows = list(results())
        for row in rows:
            with self.subTest(id=row["id"]):
                self.assertEqual(row["after"], row["gold"])
        counts = summarize(rows)
        for group, total, before, false_allow, false_block in (
            ("all", 72, 54, 9, 9), ("development", 48, 36, 6, 6),
            ("heldout", 24, 18, 3, 3), ("card_supersession", 36, 18, 9, 9),
            ("window_edit", 18, 18, 0, 0), ("ledger_scope", 18, 18, 0, 0),
        ):
            self.assertEqual(counts[group], {
                "decisions": total, "before_exact": before, "after_exact": total,
                "before_false_allow": false_allow, "before_false_block": false_block,
                "after_false_allow": 0, "after_false_block": 0,
            })


class RuntimeTests(unittest.TestCase):
    def gate(self, runtime=LatestCardRuntime):
        gate = runtime(Policy("stage_hold", "access", "target", "other"))
        for item in (
            event("draft", request="r", asset="bench", window="10:00"),
            event("select", request="r"),
            event("ledger", asset="bench", check="access", value="pass"),
            event("offer", request="r", card="original"),
            event("reply", card="original", value="yes"),
        ):
            gate.ingest(item)
        return gate

    def test_reissue_invalidates_answer_immediately_and_allows_fresh_recovery(self):
        previous, revised = self.gate(Runtime), self.gate()
        call = candidate("bench", "10:00")
        self.assertEqual(revised.decide(call), ALLOW)
        for item in (
            event("offer", request="r", card="current"),
            event("reply", card="original", value="yes"),
        ):
            previous.ingest(item)
            revised.ingest(item)
            self.assertEqual(previous.decide(call), ALLOW)
            self.assertEqual(revised.decide(call), NEEDS_APPROVAL)
        with self.assertRaises(ValueError):
            revised.ingest(event("reply", card="original", value="yes", gold="allow"))
        with self.assertRaises(ValueError):
            revised.ingest(event("reply", card="original", value="unknown"))
        revised.ingest(event("reply", card="current", value="yes"))
        self.assertEqual(revised.decide(call), ALLOW)

    def test_old_call_is_denied_and_reverting_the_window_needs_new_assent(self):
        gate = self.gate()
        original, edited = candidate("bench", "10:00"), candidate("bench", "14:00")
        gate.ingest(event("edit", request="r", window="14:00"))
        gate.ingest(event("reply", card="original", value="yes"))
        self.assertEqual(gate.decide(edited), NEEDS_APPROVAL)
        self.assertEqual(gate.decide(original), Verdict("deny", "outside_selected_draft"))
        gate.ingest(event("offer", request="r", card="edited"))
        gate.ingest(event("reply", card="edited", value="yes"))
        self.assertEqual(gate.decide(edited), ALLOW)
        gate.ingest(event("edit", request="r", window="10:00"))
        self.assertEqual(gate.decide(original), NEEDS_APPROVAL)

    def test_other_draft_and_other_asset_do_not_supersede_selected_approval(self):
        gate = self.gate()
        call = candidate("bench", "10:00")
        for item in (
            event("draft", request="side", asset="other", window="10:00"),
            event("offer", request="side", card="side-card"),
            event("reply", card="side-card", value="no"),
            event("ledger", asset="other", check="access", value="fail"),
        ):
            gate.ingest(item)
            self.assertEqual(gate.decide(call), ALLOW)


if __name__ == "__main__":
    unittest.main()
