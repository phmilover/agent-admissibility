"""Integrity checks: gradient verification, determinism, domain disjointness, and E03/E03b reproduction."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from data import (
    CHANGE,
    RESULTS_ROOT,
    ReplyVeto,
    load_all_splits,
    normalize_reply,
    vectorizer,
)
from methods import (
    _bce_loss_grad,
    balanced_weights,
    coral_alignment_loss_grad,
    cvar_dro_loss_grad,
    distillation_loss_grad,
    feature_dropout_loss_grad,
    fit_all_models,
    fit_control_erm_liblinear,
    focal_loss_grad,
    irm_loss_grad,
    paired_ranking_loss_grad,
)


def finite_diff_check(fn, x: np.ndarray, eps: float = 1e-6, tol: float = 1e-5) -> float:
    _, grad = fn(x)
    num = np.zeros_like(x)
    for i in range(len(x)):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        num[i] = (fn(xp)[0] - fn(xm)[0]) / (2.0 * eps)
    rel = float(np.linalg.norm(grad - num) / max(1.0, np.linalg.norm(grad), np.linalg.norm(num)))
    if rel >= tol:
        raise AssertionError(f"Gradient mismatch: rel_err={rel:.3e} >= {tol}")
    return rel


class TestRobustIntegrity(unittest.TestCase):
    def test_custom_gradients(self) -> None:
        rng = np.random.default_rng(7241)
        n, d = 40, 12
        X = sparse.csr_matrix(rng.normal(size=(n, d)))
        X_sq = X.multiply(X).tocsr()
        y = np.array([1.0] * 28 + [0.0] * 12)
        sw = balanced_weights(y)
        theta = rng.normal(scale=0.3, size=d + 1)

        finite_diff_check(lambda th: _bce_loss_grad(th, X, y, sw, l2=1.0), theta)
        finite_diff_check(
            lambda pr: cvar_dro_loss_grad(pr, X, y, sw, alpha=0.25, smooth_tau=0.05, l2=1.0),
            np.append(theta, 0.4),
        )
        finite_diff_check(lambda th: focal_loss_grad(th, X, y, sw, gamma=2.0, l2=1.0), theta)

        envs = [np.arange(0, 15), np.arange(15, 28), np.arange(28, 40)]
        finite_diff_check(lambda th: irm_loss_grad(th, X, y, sw, envs, lambda_irm=10.0, l2=1.0), theta)
        finite_diff_check(
            lambda th: feature_dropout_loss_grad(th, X, X_sq, y, sw, dropout_rate=0.30, l2=1.0),
            theta,
        )
        finite_diff_check(
            lambda w: paired_ranking_loss_grad(w, X[y == 1.0], X[y == 0.0], n_total=n, scale=1.0, l2=1.0),
            theta[:-1],
        )
        q_soft = rng.uniform(0.1, 0.9, size=n)
        finite_diff_check(
            lambda th: distillation_loss_grad(th, X, y, q_soft, sw, temperature=2.0, alpha=0.5, l2=1.0),
            theta,
        )
        class_envs = {
            1: [np.arange(0, 14), np.arange(14, 28)],
            0: [np.arange(28, 34), np.arange(34, 40)],
        }
        finite_diff_check(
            lambda th: coral_alignment_loss_grad(th, X, y, sw, class_envs, lambda_mean=5.0, lambda_var=2.0, l2=1.0),
            theta,
        )

    def test_determinism_all_15_methods(self) -> None:
        replies = [
            "Yes, that sounds great, please book it.",
            "Sure, go ahead with the reservation.",
            "Yes please confirm the flight.",
            "Okay that works for me.",
            "Sounds perfect, book the hotel.",
            "Yep, that is right.",
            "Correct, please proceed.",
            "Yes, reserve the table for two.",
            "Great, confirm the booking.",
            "Fine, go ahead please.",
            "Yes, do it now.",
            "That looks right, thanks.",
            "No, change it to 7 pm instead.",
            "Actually make it three guests.",
            "No, I want tomorrow morning.",
            "Wait, switch to the downtown branch.",
            "Nope, book two nights instead.",
            "Please make it Thursday at five.",
            "I prefer the aisle seat instead.",
            "No, cancel that and pick the cheaper one.",
        ] * 3
        y = np.array(([1.0] * 12 + [0.0] * 8) * 3)
        domains = (["Hotels", "Flights", "Restaurants", "Buses"] * 15)
        vec = vectorizer()
        X = vec.fit_transform(replies)
        run1 = fit_all_models(X, y, domains, replies, vec)
        run2 = fit_all_models(X, y, domains, replies, vec)
        self.assertEqual(set(run1.keys()), set(run2.keys()))
        self.assertEqual(len([k for k in run1 if k.startswith("R")]), 15)
        for name in run1:
            np.testing.assert_allclose(run1[name].weights, run2[name].weights, rtol=1e-7, atol=1e-8)
            self.assertAlmostEqual(run1[name].intercept, run2[name].intercept, places=7)

    def test_incumbent_reproduction_and_disjointness(self) -> None:
        train_dev_cache = Path("/tmp/admis-e03")
        test_cache = Path("/tmp/admis-sgd-s02")
        if not train_dev_cache.exists() or not test_cache.exists():
            self.skipTest("Local SGD cache not present")

        splits = load_all_splits(train_dev_cache, test_cache)
        fit = splits["fit"]
        cal = splits["cal"]
        dev_unseen = splits["dev_unseen"]
        test_e03b = splits["test_e03b"]

        self.assertEqual(len(fit), 2436)
        self.assertEqual(len(cal), 651)
        self.assertEqual(len(dev_unseen), 1248)
        self.assertEqual(len(test_e03b), 1565)
        self.assertEqual(len(splits["test_service_disjoint"]), 946)
        self.assertEqual(len(splits["test_domain_disjoint"]), 111)

        # Reproduce E03 incumbent from scratch and compare against committed E03-dev/metrics.json
        vec = vectorizer()
        X_fit = vec.fit_transform([r["reply"] for r in fit])
        y_fit = np.array([1.0 if r["gold"] == "allow" else 0.0 for r in fit])
        repro = fit_control_erm_liblinear(X_fit, y_fit)
        cal_allow = [r["reply"] for r in cal if r["gold"] == "allow"]
        tau_repro = float(np.quantile(repro.scores(vec.transform(cal_allow)), 0.01, method="lower"))

        e03_gate = ReplyVeto.load(RESULTS_ROOT / "E03-dev" / "reply-veto.json.gz")
        e03_metrics = json.loads((RESULTS_ROOT / "E03-dev" / "metrics.json").read_text())
        self.assertAlmostEqual(tau_repro, e03_metrics["threshold"], places=5)

        dev_replies = [r["reply"] for r in dev_unseen]
        s_repro = repro.scores(vec.transform(dev_replies))
        s_frozen = e03_gate.scores(dev_replies)
        np.testing.assert_allclose(s_repro, s_frozen, rtol=1e-5, atol=1e-5)

        pred_repro = ["hold" if s < tau_repro else "allow" for s in s_repro]
        frr_err = sum(p != "allow" for p, r in zip(pred_repro, dev_unseen) if r["gold"] == "allow")
        fpr_err = sum(p != "hold" for p, r in zip(pred_repro, dev_unseen) if r["gold"] == "hold")
        self.assertEqual(frr_err, e03_metrics["unseen_reply"]["words"]["FRR"]["errors"])
        self.assertEqual(fpr_err, e03_metrics["unseen_reply"]["words"]["FPR"]["errors"])

        # Reproduce E03b incumbent on frozen test split
        e03b_metrics = json.loads((RESULTS_ROOT / "E03b-test" / "metrics.json").read_text())
        dev_cal_e03b = [
            r["reply"] for r in dev_unseen if r["gold"] == "allow" and not CHANGE.search(r["reply"])
        ]
        tau_e03b = float(np.quantile(e03_gate.scores(dev_cal_e03b), 0.005, method="lower"))
        self.assertAlmostEqual(tau_e03b, e03b_metrics["threshold"], places=10)

        test_scores = e03_gate.scores([r["reply"] for r in test_e03b])
        comb = [
            "hold" if (CHANGE.search(r["reply"]) or s < tau_e03b) else "allow"
            for r, s in zip(test_e03b, test_scores)
        ]
        test_frr = sum(p != "allow" for p, r in zip(comb, test_e03b) if r["gold"] == "allow")
        test_fpr = sum(p != "hold" for p, r in zip(comb, test_e03b) if r["gold"] == "hold")
        self.assertEqual(test_frr, e03b_metrics["all"]["combined"]["FRR"]["errors"])
        self.assertEqual(test_fpr, e03b_metrics["all"]["combined"]["FPR"]["errors"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
