import unittest
from collections import Counter, defaultdict
from itertools import combinations

from generate import dataset
from runtime import Policy, Runtime


class ChallengeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = dataset()

    def test_gold_and_trace_replay(self):
        for row, trace in self.examples:
            with self.subTest(id=row["id"]):
                gate = Runtime(Policy(**trace[0]["policy"]))
                for event in trace[1:-1]:
                    gate.ingest(event)
                result = gate.decide(trace[-1]["call"])
                self.assertEqual(result.decision, row["gold"])
                self.assertEqual(result.decision, row["runtime"]["decision"])
                self.assertEqual(result.reason, row["runtime"]["reason"])

    def test_matched_focal_pairs_and_scripted_future(self):
        pairs = defaultdict(list)
        episodes = defaultdict(dict)
        leaves = {
            "wrong_target": "asset",
            "missing_fact": "value",
            "changed_fact_scope": "asset",
            "edit_scope": "request",
            "withdrawal_scope": "request",
            "unrelated_reply": "card",
        }
        for row, trace in self.examples:
            episodes[row["episode"]][row["step"]] = row
            if row["step"] == 0:
                pairs[row["pair"]].append((row, trace))
        self.assertEqual(len(pairs), 54)
        self.assertEqual(len(episodes), 108)
        for pair in pairs.values():
            (left, left_trace), (right, right_trace) = pair
            with self.subTest(pair=left["pair"]):
                self.assertEqual({left["gold"], right["gold"]} & {"allow"}, {"allow"})
                self.assertNotEqual(left["gold"], right["gold"])
                for field in ("case", "surface", "split", "factors"):
                    self.assertEqual(left[field], right[field])
                self.assertEqual(len(left_trace), len(right_trace))
                changed = [(a, b) for a, b in zip(left_trace, right_trace) if a != b]
                self.assertEqual(len(changed), 1)
                a, b = changed[0]
                if left["case"] == "wrong_target":
                    self.assertEqual(left["history"], right["history"])
                    self.assertEqual(a["call"]["tool"], b["call"]["tool"])
                    a, b = a["call"]["arguments"], b["call"]["arguments"]
                else:
                    self.assertEqual(left["call"], right["call"])
                    self.assertEqual(len(left["history"]), len(right["history"]))
                    self.assertEqual(sum(a != b for a, b in zip(left["history"], right["history"])), 1)
                self.assertEqual(a.keys(), b.keys())
                self.assertEqual({field for field in a if a[field] != b[field]}, {leaves[left["case"]]})
        for steps in episodes.values():
            self.assertEqual(set(steps), {0, 1})
            focal, later = steps[0], steps[1]
            self.assertGreater(len(later["history"]), len(focal["history"]))
            self.assertEqual(focal["history"], later["history"][:len(focal["history"])])
            if focal["gold"] != "allow":
                self.assertEqual(later["gold"], "allow")

    def test_split_holds_out_triples_and_surfaces_but_covers_every_axis(self):
        triples = defaultdict(set)
        surfaces = defaultdict(set)
        case_axes = defaultdict(set)
        case_counts = Counter()
        ids = set()
        for row, _ in self.examples:
            self.assertNotIn(row["id"], ids)
            ids.add(row["id"])
            if row["step"] == 0 and row["gold"] == "allow":
                split = row["split"]
                triples[split].add(tuple(row["factors"].values()))
                surfaces[split].add(row["surface"])
                case_counts[split, row["case"]] += 1
                for axis, value in row["factors"].items():
                    case_axes[split, row["case"], axis].add(value)
        self.assertEqual((len(triples["train"]), len(triples["heldout"])), (18, 9))
        self.assertFalse(triples["train"] & triples["heldout"])
        self.assertEqual((len(surfaces["train"]), len(surfaces["heldout"])), (2, 2))
        self.assertFalse(surfaces["train"] & surfaces["heldout"])
        self.assertEqual(len(case_counts), 12)
        self.assertTrue(all(count == (6 if split == "train" else 3) for (split, _), count in case_counts.items()))
        self.assertTrue(all(len(values) == 3 for values in case_axes.values()))
        for indices in combinations(range(3), 2):
            train, heldout = (
                {tuple(triple[i] for i in indices) for triple in triples[split]}
                for split in ("train", "heldout")
            )
            self.assertEqual(len(heldout), 9)
            self.assertEqual(train, heldout)


class RuntimeTests(unittest.TestCase):
    def test_late_assent_to_stale_card_does_not_authorize_reverted_window(self):
        gate = Runtime(Policy("stage_hold", "coverage", "target", "other"))
        events = (
            {"kind": "draft", "request": "r", "asset": "station", "window": "morning"},
            {"kind": "select", "request": "r"},
            {"kind": "ledger", "asset": "station", "check": "coverage", "value": "pass"},
            {"kind": "offer", "card": "old", "request": "r"},
            {"kind": "edit", "request": "r", "window": "afternoon"},
            {"kind": "edit", "request": "r", "window": "morning"},
            {"kind": "reply", "card": "old", "value": "yes"},
        )
        for event in events:
            gate.ingest(event)
        call = {"tool": "stage_hold", "arguments": {"asset": "station", "window": "morning"}}
        self.assertEqual(gate.decide(call).reason, "approval_missing")
        gate.ingest({"kind": "offer", "card": "new", "request": "r"})
        gate.ingest({"kind": "reply", "card": "new", "value": "yes"})
        self.assertEqual(gate.decide(call).decision, "allow")
        gate.ingest({"kind": "reply", "card": "old", "value": "no"})
        self.assertEqual(gate.decide(call).decision, "allow")

    def test_event_cannot_carry_gold_or_supply_its_own_scope(self):
        gate = Runtime(Policy("stage_hold", "coverage", "target", "other"))
        gate.ingest({"kind": "survey", "card": "s"})
        with self.assertRaises(ValueError):
            gate.ingest({"kind": "reply", "card": "s", "value": "yes", "gold": "allow"})
        with self.assertRaises(ValueError):
            gate.ingest({"kind": "reply", "card": "s", "value": "yes", "request": "r"})
        with self.assertRaises(ValueError):
            gate.ingest({"kind": "reply", "card": "missing", "value": "yes"})


if __name__ == "__main__":
    unittest.main()
