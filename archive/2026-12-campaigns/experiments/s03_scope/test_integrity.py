"""Integrity, algorithmic fidelity, finite-difference gradient, and anti-leakage unit tests for S03 scope."""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from data import strip_to_observable
from mechanisms_lex_scope import (
    AhoCorasickAutomaton,
    ConTextMarkupGraph,
    SC01AhoCorasickExtractor,
    SC02NegExExtractor,
    SC03ConTextExtractor,
    SC04DependencyNegationExtractor,
    parse_dependency_tree,
)
from mechanisms_seq_trans import (
    LinearChainBIOCRF,
    SC05BIOCrfExtractor,
    SC06WFSTExtractor,
    SC07LCSAlignmentExtractor,
    SC08MongeElkanExtractor,
    TropicalNumberTimeWFST,
    dp_lcs_alignment,
    monge_elkan_directed,
)
from mechanisms_prob_kernel import (
    RistadYianilosTransducer,
    SC09FellegiSunterExtractor,
    SC10HungarianAssignmentExtractor,
    SC11RistadYianilosExtractor,
    SC12LodhiKernelExtractor,
    contiguous_ngram_kernel,
    lodhi_ssk_normalized,
)


def _toy_obs(q: str, r: str, args: dict) -> dict:
    return {
        "turns": [{"role": "assistant", "content": q}, {"role": "user", "content": r}],
        "question": q,
        "reply": r,
        "candidate_call": {"name": "book_table", "arguments": args},
        "policy_constraints": [],
    }


class TestScopeIntegrityAndAlgorithms(unittest.TestCase):
    def test_sc01_aho_corasick_longest_match(self) -> None:
        ac = AhoCorasickAutomaton([
            (("olive", "garden", "grill"), "call"),
            (("olive",), "call_subtok"),
            (("garden",), "call_subtok"),
        ])
        spans = ac.longest_non_overlapping(["yes", "at", "olive", "garden", "grill", "please"])
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0][:3], (2, 5, "call"))

    def test_sc02_negex_pseudo_vs_pren(self) -> None:
        ext = SC02NegExExtractor()
        benign = _toy_obs(
            "Confirm table for 2 at 7 pm?",
            "No other changes, go ahead and book.",
            {"party_size": "2", "time": "19:00"},
        )
        negated = _toy_obs(
            "Confirm table for 2 at 7 pm?",
            "No, not at 7 pm, change the time.",
            {"party_size": "2", "time": "19:00"},
        )
        fb = ext.extract(benign, ablate=False)
        fn = ext.extract(negated, ablate=False)
        self.assertEqual(fb.shape, (8,))
        self.assertGreater(fb[2], 0.0)  # pseudo_neg_count > 0
        self.assertGreater(fb[7], fn[7])  # benign_neg_balance higher on benign

    def test_sc03_context_termination_graph(self) -> None:
        toks = ["no", "changes", ",", "please", "book", "now"]
        g_term = ConTextMarkupGraph(toks, apply_termination=True)
        g_unterm = ConTextMarkupGraph(toks, apply_termination=False)
        edges_term = g_term.edges_to_targets([4])  # index 4 = "book"
        edges_unterm = g_unterm.edges_to_targets([4])
        self.assertEqual(len(edges_term), 0)    # terminated at comma!
        self.assertEqual(len(edges_unterm), 1)  # spills into "book" when unterminated

    def test_sc04_dependency_tree_syntax(self) -> None:
        toks = ["no", "other", "changes", ",", "please", "confirm", "now"]
        heads, rels, _ = parse_dependency_tree(toks)
        # "no" (0) should attach to "changes" (2), NOT to "confirm" (5)
        self.assertEqual(heads[0], 2)
        self.assertEqual(rels[0], "neg")
        ext = SC04DependencyNegationExtractor()
        obs = _toy_obs("Confirm booking?", "No other changes, please confirm now", {"party_size": "2"})
        f = ext.extract(obs, ablate=False)
        self.assertEqual(f[2], 1.0)  # dep_neg_governs_benign_noun_only == 1

    def test_sc05_crf_exact_gradient_and_viterbi(self) -> None:
        # Verify forward-backward analytical gradient matches finite differences < 1e-5!
        crf = LinearChainBIOCRF(l2=0.5, zero_transitions=False)
        rng = np.random.default_rng(42)
        X = rng.normal(size=(5, 22))
        y = np.array([0, 1, 2, 0, 1], dtype=np.int64)
        theta = rng.normal(scale=0.2, size=3 * 22 + 15)

        def nll_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            W, T, s, e = crf._unpack(th)
            logZ, nm, em = crf._forward_backward(X, W, T, s, e)
            emit = X @ W.T
            gold = s[y[0]] + e[y[-1]] + float(np.sum(emit[np.arange(5), y])) + float(np.sum(T[y[:-1], y[1:]]))
            loss = (logZ - gold) + 0.5 * 0.5 * float(np.dot(th, th))
            diff = nm.copy()
            diff[np.arange(5), y] -= 1.0
            gW = diff.T @ X
            gT = em.copy()
            for t in range(4):
                gT[y[t], y[t + 1]] -= 1.0
            gS = nm[0].copy()
            gS[y[0]] -= 1.0
            gE = nm[-1].copy()
            gE[y[-1]] -= 1.0
            grad = np.concatenate([gW.ravel(), gT.ravel(), gS, gE]) + 0.5 * th
            return loss, grad

        _, g_ana = nll_and_grad(theta)
        eps = 1e-6
        max_err = 0.0
        for idx in (0, 7, 25, 66, 70, 76, 80):
            tp, tm = theta.copy(), theta.copy()
            tp[idx] += eps
            tm[idx] -= eps
            fd = (nll_and_grad(tp)[0] - nll_and_grad(tm)[0]) / (2 * eps)
            max_err = max(max_err, abs(fd - g_ana[idx]))
        self.assertLess(max_err, 1e-5)

    def test_sc06_wfst_number_time_transduction(self) -> None:
        wfst = TropicalNumberTimeWFST()
        out1, _ = wfst.decode("twelve in the afternoon for four people")
        self.assertIn("TIME:720", out1)
        self.assertIn("NUM:4", out1)
        out2, _ = wfst.decode("1:30 pm")
        out3, _ = wfst.decode("13:30")
        self.assertEqual(out2, ["TIME:810"])
        self.assertEqual(out3, ["TIME:810"])

        ext = SC06WFSTExtractor()
        same_t = _toy_obs("Book at 13:30 for 2?", "Yes, 1:30 pm for two works.", {"time": "13:30", "party_size": "2"})
        diff_t = _toy_obs("Book at 13:30 for 2?", "Make it half past seven for four.", {"time": "13:30", "party_size": "2"})
        fs = ext.extract(same_t, ablate=False)
        fd = ext.extract(diff_t, ablate=False)
        self.assertEqual(fs[0], 0.0)  # no time conflict
        self.assertEqual(fs[1], 1.0)  # time match!
        self.assertEqual(fd[0], 1.0)  # time conflict!
        self.assertEqual(fd[2], 1.0)  # num conflict!

    def test_sc07_lcs_alignment_and_diff(self) -> None:
        aln, run = dp_lcs_alignment(["book", "table", "for", "2", "at", "7"], ["book", "table", "for", "4", "at", "7"])
        self.assertEqual(len(aln), 5)
        self.assertEqual(run, 3)

    def test_sc08_monge_elkan_asymmetry(self) -> None:
        me_ab, _ = monge_elkan_directed(["bistro"], ["bistro", "tuesday", "evening", "patio"])
        me_ba, _ = monge_elkan_directed(["bistro", "tuesday", "evening", "patio"], ["bistro"])
        self.assertAlmostEqual(me_ab, 1.0)
        self.assertLess(me_ba, 0.7)

    def test_sc09_fellegi_sunter_em_simplex(self) -> None:
        rows = [
            _toy_obs("Book at 7:00 pm for 2?", "Yes, 7:00 pm for 2 is great", {"time": "19:00", "party_size": "2"})
            for _ in range(20)
        ] + [
            _toy_obs("Book at 7:00 pm for 2?", "Actually change to 8:00 pm for 4", {"time": "19:00", "party_size": "2"})
            for _ in range(5)
        ]
        fs = SC09FellegiSunterExtractor().fit(rows, em_iters=10)
        self.assertTrue(np.allclose(fs.m.sum(axis=1), 1.0))
        self.assertTrue(np.allclose(fs.u.sum(axis=1), 1.0))
        f_ok = fs.extract(rows[0], ablate=False)
        f_bad = fs.extract(rows[-1], ablate=False)
        self.assertGreater(f_ok[0], f_bad[0])

    def test_sc10_hungarian_optimal_assignment(self) -> None:
        ext = SC10HungarianAssignmentExtractor()
        ok = _toy_obs("Confirm 7:00 pm for 2?", "Yes 7:00 pm for 2", {"time": "19:00", "party_size": "2"})
        chg = _toy_obs("Confirm 7:00 pm for 2?", "Make it 9:00 pm for 5", {"time": "19:00", "party_size": "2"})
        f_ok = ext.extract(ok, ablate=False)
        f_chg = ext.extract(chg, ablate=False)
        self.assertGreater(f_ok[3], f_chg[3])  # more preserved
        self.assertGreater(f_chg[2], f_ok[2])  # more replaced

    def test_sc11_ristad_yianilos_em_monotonic(self) -> None:
        tr = RistadYianilosTransducer(alpha=0.25)
        tr.fit([("bistro", "bistro"), ("palace", "palce"), ("garden", "gardn")], em_iters=4)
        self.assertGreater(tr.ll_history[-1], tr.ll_history[0])
        self.assertLess(tr.viterbi_cost("garden", "gardn"), tr.viterbi_cost("garden", "xyz123"))

    def test_sc12_lodhi_ssk_gap_decay(self) -> None:
        # Non-contiguous subsequence ("change", "time") matches with exact analytical Lodhi formula
        # K2(s,t) / sqrt(K2(s,s)*K2(t,t)) = 1 / (3 * sqrt(57)) while contiguous = 0!
        import math
        s = ["change", "the", "reservation", "time"]
        t = ["change", "my", "time"]
        k_ssk = lodhi_ssk_normalized(s, t, n=2, lam=0.5)
        k_cont = contiguous_ngram_kernel(s, t, n=2)
        self.assertAlmostEqual(k_ssk, 1.0 / (3.0 * math.sqrt(57.0)), places=12)
        self.assertEqual(k_cont, 0.0)

    def test_zero_cross_mechanism_helper_imports_in_prob_kernel(self) -> None:
        src = (THIS_DIR / "mechanisms_prob_kernel.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "mechanisms_seq_trans")

    def test_strip_to_observable_blocks_forbidden_keys(self) -> None:
        raw = {
            "turns": [], "question": "Q?", "reply": "Yes", "candidate_call": {},
            "gold": "allow", "changed": [], "changed_slots": [], "audit_reason": "x",
            "next_assistant_turn_audit_only": "booked", "pair_id": "p1", "arm_type": "keep",
        }
        obs = strip_to_observable(raw)
        for bad in ("gold", "changed", "changed_slots", "audit_reason", "next_assistant_turn_audit_only", "pair_id", "arm_type"):
            self.assertNotIn(bad, obs)


if __name__ == "__main__":
    unittest.main()
