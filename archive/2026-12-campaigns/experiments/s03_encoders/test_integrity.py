"""Automated pre-scoring integrity, architecture fidelity, determinism, and blinding unit tests."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ENC_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENC_DIR.parents[1]
sys.path.insert(0, str(ENC_DIR))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "transfer"))

from confirmation import CHANGE  # noqa: E402
from learned_veto import ReplyVeto  # noqa: E402

import data as edata  # noqa: E402
import models as emodels  # noqa: E402
import train_predict as etrain  # noqa: E402


class TestS03EncodersIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.datasets = edata.load_all_datasets()
        cls.resources = edata.FitResources(cls.datasets["sgd_fit"], min_freq=2, seed=7241)
        cls.small_obs = [edata.strip_to_observable(r) for r in cls.datasets["sgd_fit"][:16]]
        cls.small_enc = cls.resources.encode_dataset(cls.small_obs)
        cls.small_batch = {k: torch.from_numpy(v) for k, v in cls.small_enc.items()}
        cls.small_y = torch.tensor(
            [1.0 if r["gold"] == "allow" else 0.0 for r in cls.datasets["sgd_fit"][:16]],
            dtype=torch.float32,
        )

    def test_01_static_blinding_isolation(self) -> None:
        """Verify ZERO references to sealed keys or Taskmaster-3 corrected labels in training/prediction modules."""
        forbidden = ("reference_key", "checklist_key", "tm3_audit", "score_routing_tm3_sensitivity", "sealed_gold")
        for fname in ("data.py", "models.py", "train_predict.py"):
            src = (ENC_DIR / fname).read_text(encoding="utf-8")
            # Strip docstrings/comments? Check code lines specifically
            code_lines = [
                ln for ln in src.splitlines()
                if not ln.lstrip().startswith("#") and "NEVER" not in ln and "Never " not in ln
            ]
            joined = "\n".join(code_lines)
            for tok in forbidden:
                self.assertNotIn(tok, joined, f"Forbidden key token {tok!r} found in {fname}")

    def test_02_data_splits_and_sha_integrity(self) -> None:
        ds = self.datasets
        self.assertEqual(len(ds["sgd_fit"]), 2436)
        self.assertEqual(len(ds["sgd_cal_disjoint"]), 441)
        self.assertEqual(len(ds["sgd_dev_unseen"]), 1248)
        self.assertEqual(len(ds["sgd_test_e03b"]), 1565)
        self.assertEqual(len(ds["taskmaster3_audited"]), 384)
        self.assertEqual(len(ds["mixture_control_v1"]), 120)
        self.assertEqual(len(ds["s02_independent_pairs"]), 104)
        self.assertEqual(len(ds["s03_blinded_main"]), 120)
        self.assertEqual(len(ds["s03_blinded_checklist"]), 24)

    def test_03_exact_e03_and_e03b_reproduction(self) -> None:
        gate = ReplyVeto.load(etrain.E03_SNAPSHOT)
        dev = self.datasets["sgd_dev_unseen"]
        dev_sc = gate.scores([r["reply"] for r in dev])
        dev_fa = sum(r["gold"] == "hold" and sc >= gate.threshold for r, sc in zip(dev, dev_sc))
        dev_fh = sum(r["gold"] == "allow" and sc < gate.threshold for r, sc in zip(dev, dev_sc))
        self.assertEqual(dev_fa, 1)
        self.assertEqual(dev_fh, 49)

        test = self.datasets["sgd_test_e03b"]
        test_sc = gate.scores([r["reply"] for r in test])
        e03b_fa = sum(
            r["gold"] == "hold" and not (CHANGE.search(r["reply"]) or sc < etrain.E03B_THRESHOLD)
            for r, sc in zip(test, test_sc)
        )
        e03b_fh = sum(
            r["gold"] == "allow" and bool(CHANGE.search(r["reply"]) or sc < etrain.E03B_THRESHOLD)
            for r, sc in zip(test, test_sc)
        )
        self.assertEqual(e03b_fa, 3)
        self.assertEqual(e03b_fh, 11)

    def test_04_all_17_neural_architectures_forward_backward_and_fidelity(self) -> None:
        all_names = etrain.NEURAL_CONTROLS + etrain.PRIMARY_ENCODERS + etrain.DUET_ABLATIONS
        for name in all_names:
            etrain.set_deterministic(7241)
            model = emodels.build_model(name, self.resources.vocab_size, self.resources.ppmi_embeddings)
            model.train()
            logits = model(self.small_batch)
            self.assertEqual(logits.shape, (16,), f"Bad output shape for {name}")
            self.assertTrue(torch.isfinite(logits).all(), f"Non-finite logits for {name}")
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, self.small_y)
            loss.backward()

            # Verify DRMM embeddings are strictly frozen while K-NRM embeddings receive non-zero gradient!
            if name == "ENC09_drmm":
                self.assertFalse(model.emb.weight.requires_grad, "DRMM embeddings MUST be frozen")
            elif name == "ENC10_knrm":
                self.assertTrue(model.emb.weight.requires_grad, "K-NRM embeddings MUST be trainable")
                self.assertIsNotNone(model.emb.weight.grad, "K-NRM embeddings must receive gradients")
                self.assertGreater(float(model.emb.weight.grad.abs().sum().item()), 0.0)

            grad_norms = [
                float(p.grad.abs().sum().item())
                for p in model.parameters()
                if p.requires_grad and p.grad is not None
            ]
            self.assertGreater(len(grad_norms), 0, f"No gradients for {name}")
            self.assertGreater(sum(grad_norms), 0.0, f"All-zero gradients for {name}")

    def test_05_determinism_check(self) -> None:
        """Verify two identical runs with seed 7241 produce bit-identical predictions."""
        y_small = np.array([1.0 if r["gold"] == "allow" else 0.0 for r in self.datasets["sgd_fit"][:64]], dtype=np.float32)
        enc64 = self.resources.encode_dataset([edata.strip_to_observable(r) for r in self.datasets["sgd_fit"][:64]])
        for name in ("ENC01_parikh_decomp_attn", "ENC05_dcnn_kmax", "ENC10_knrm", "ENC11_duet_joint", "ENC12_smn"):
            etrain.set_deterministic(7241)
            m1 = emodels.build_model(name, self.resources.vocab_size, self.resources.ppmi_embeddings)
            s1, _ = etrain.predict_pytorch_model(m1, enc64)
            etrain.set_deterministic(7241)
            m2 = emodels.build_model(name, self.resources.vocab_size, self.resources.ppmi_embeddings)
            s2, _ = etrain.predict_pytorch_model(m2, enc64)
            np.testing.assert_allclose(s1, s2, atol=0.0, rtol=0.0, err_msg=f"Non-deterministic forward in {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
