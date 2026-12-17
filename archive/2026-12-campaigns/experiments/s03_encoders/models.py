"""12 genuinely distinct peer-reviewed neural relational text encoders + DUET ablations + matched controls.

Every architecture faithfully implements its primary paper's core relational representation mechanism
miniaturized for reproducible CPU execution on Apple Silicon / x86 with deterministic seeds.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import DUET_CHAR_BUCKETS, EMBED_DIM, FASTTEXT_BUCKETS, MAX_Q_LEN, MAX_R_LEN, PAD_ID


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1)
    denom = m.sum(dim=1).clamp(min=1.0)
    return (x * m).sum(dim=1) / denom


def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1)
    x_masked = x.masked_fill(m < 0.5, -1e4)
    out = x_masked.max(dim=1).values
    has_any = (mask.sum(dim=1, keepdim=True) > 0.5).float()
    return out * has_any


def masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    s = scores.masked_fill(mask < 0.5, -1e4)
    w = F.softmax(s, dim=dim)
    w = w * mask
    return w / w.sum(dim=dim, keepdim=True).clamp(min=1e-8)


def last_valid_step(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Gather the last unmasked step per sequence (B, L, D) -> (B, D)."""
    lengths = mask.sum(dim=1).long().clamp(min=1) - 1
    idx = lengths.view(-1, 1, 1).expand(-1, 1, h.size(-1))
    return h.gather(1, idx).squeeze(1)


# ---------------------------------------------------------------------------
# Same-Capacity Matched Neural Controls (C3 reply-only, C4 non-relational Q+R)
# ---------------------------------------------------------------------------


class ReplyOnlyMLPControl(nn.Module):
    """C3: Same-capacity reply-only neural control (no question input, no relational ops)."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.net = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(embed_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        r_emb = self.emb(batch["r_ids"])
        feat = torch.cat([masked_mean(r_emb, batch["r_mask"]), masked_max(r_emb, batch["r_mask"])], dim=-1)
        return self.net(feat).squeeze(-1)


class PairConcatMLPControl(nn.Module):
    """C4: Same-capacity non-relational (Q, R) concat MLP control (no attention/conv/RNN/kernels)."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.net = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(embed_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        q_emb = self.emb(batch["q_ids"])
        r_emb = self.emb(batch["r_ids"])
        feat = torch.cat([masked_mean(q_emb, batch["q_mask"]), masked_mean(r_emb, batch["r_mask"])], dim=-1)
        return self.net(feat).squeeze(-1)


# ---------------------------------------------------------------------------
# ENC01: Decomposable Attention (Parikh et al., EMNLP 2016)
# ---------------------------------------------------------------------------


class ParikhDecomposableAttention(nn.Module):
    """ENC01: Order-free Attend -> Compare -> Aggregate (Parikh et al., EMNLP 2016, Eqs. 1-6)."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.F = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.G = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.H = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        q_mask = batch["q_mask"]
        r_mask = batch["r_mask"]
        a = self.proj(self.emb(batch["q_ids"])) * q_mask.unsqueeze(-1)
        b = self.proj(self.emb(batch["r_ids"])) * r_mask.unsqueeze(-1)

        # 1. Attend: e_ij = F(a_i)^T F(b_j)
        fa = self.F(a)
        fb = self.F(b)
        e = torch.bmm(fa, fb.transpose(1, 2)) / math.sqrt(fa.size(-1))

        w_q2r = masked_softmax(e, r_mask.unsqueeze(1), dim=-1)
        w_r2q = masked_softmax(e.transpose(1, 2), q_mask.unsqueeze(1), dim=-1)

        beta = torch.bmm(w_q2r, b)   # aligned reply for each Q token
        alpha = torch.bmm(w_r2q, a)  # aligned Q for each R token

        # 2. Compare: independent local comparison
        v1_i = self.G(torch.cat([a, beta], dim=-1)) * q_mask.unsqueeze(-1)
        v2_j = self.G(torch.cat([b, alpha], dim=-1)) * r_mask.unsqueeze(-1)

        # 3. Aggregate: sum pooling (normalized by sqrt length for numerical stability)
        v1 = v1_i.sum(dim=1) / q_mask.sum(dim=1, keepdim=True).clamp(min=1.0).sqrt()
        v2 = v2_j.sum(dim=1) / r_mask.sum(dim=1, keepdim=True).clamp(min=1.0).sqrt()

        return self.H(torch.cat([v1, v2], dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# ENC02: ESIM (Chen et al., ACL 2017)
# ---------------------------------------------------------------------------


class ESIMModel(nn.Module):
    """ENC02: BiLSTM encoding -> local inference alignment -> BiLSTM composition (Chen et al., ACL 2017)."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, lstm_hidden: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.drop = nn.Dropout(0.2)
        self.enc_lstm = nn.LSTM(embed_dim, lstm_hidden, batch_first=True, bidirectional=True)
        d_bi = lstm_hidden * 2  # 32
        self.proj = nn.Sequential(nn.Linear(d_bi * 4, d_bi), nn.ReLU(), nn.Dropout(0.2))
        self.comp_lstm = nn.LSTM(d_bi, lstm_hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(d_bi * 4, d_bi),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(d_bi, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        q_mask = batch["q_mask"]
        r_mask = batch["r_mask"]
        a_bar, _ = self.enc_lstm(self.drop(self.emb(batch["q_ids"])))
        b_bar, _ = self.enc_lstm(self.drop(self.emb(batch["r_ids"])))
        a_bar = a_bar * q_mask.unsqueeze(-1)
        b_bar = b_bar * r_mask.unsqueeze(-1)

        # Local inference alignment
        e = torch.bmm(a_bar, b_bar.transpose(1, 2)) / math.sqrt(a_bar.size(-1))
        a_tilde = torch.bmm(masked_softmax(e, r_mask.unsqueeze(1), dim=-1), b_bar)
        b_tilde = torch.bmm(masked_softmax(e.transpose(1, 2), q_mask.unsqueeze(1), dim=-1), a_bar)

        m_a = torch.cat([a_bar, a_tilde, a_bar - a_tilde, a_bar * a_tilde], dim=-1)
        m_b = torch.cat([b_bar, b_tilde, b_bar - b_tilde, b_bar * b_tilde], dim=-1)

        v_a, _ = self.comp_lstm(self.proj(m_a) * q_mask.unsqueeze(-1))
        v_b, _ = self.comp_lstm(self.proj(m_b) * r_mask.unsqueeze(-1))

        pooled = torch.cat(
            [
                masked_mean(v_a, q_mask),
                masked_max(v_a, q_mask),
                masked_mean(v_b, r_mask),
                masked_max(v_b, r_mask),
            ],
            dim=-1,
        )
        return self.head(pooled).squeeze(-1)


# ---------------------------------------------------------------------------
# ENC03: BiMPM (Wang, Hamza & Florian, IJCAI 2017)
# ---------------------------------------------------------------------------


class BiMPMModel(nn.Module):
    """ENC03: Bilateral 4-strategy Multi-Perspective Matching (Wang et al., IJCAI 2017)."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden: int = 16, n_persp: int = 8):
        super().__init__()
        self.hidden = hidden
        self.n_persp = n_persp
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.drop = nn.Dropout(0.2)
        self.ctx_lstm = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=True)

        # Perspective weights for 4 strategies x 2 directions (fw/bw)
        self.W_full_fw = nn.Parameter(torch.empty(n_persp, hidden))
        self.W_full_bw = nn.Parameter(torch.empty(n_persp, hidden))
        self.W_max_fw = nn.Parameter(torch.empty(n_persp, hidden))
        self.W_max_bw = nn.Parameter(torch.empty(n_persp, hidden))
        self.W_att_fw = nn.Parameter(torch.empty(n_persp, hidden))
        self.W_att_bw = nn.Parameter(torch.empty(n_persp, hidden))
        self.W_maxatt_fw = nn.Parameter(torch.empty(n_persp, hidden))
        self.W_maxatt_bw = nn.Parameter(torch.empty(n_persp, hidden))
        for p in (
            self.W_full_fw, self.W_full_bw, self.W_max_fw, self.W_max_bw,
            self.W_att_fw, self.W_att_bw, self.W_maxatt_fw, self.W_maxatt_bw,
        ):
            nn.init.uniform_(p, -0.5, 0.5)

        match_dim = 8 * n_persp  # 4 strategies * 2 directions * l perspectives = 64
        self.agg_lstm = nn.LSTM(match_dim, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden * 4, 32),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    @staticmethod
    def _mp_cos_pair(v1: torch.Tensor, v2: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """Element-wise multi-perspective cosine between (B, L, D) and (B, L, D) -> (B, L, P)."""
        # v1, v2: (B, L, 1, D), W: (1, 1, P, D)
        a = v1.unsqueeze(2) * W.view(1, 1, *W.shape)
        b = v2.unsqueeze(2) * W.view(1, 1, *W.shape)
        return F.cosine_similarity(a, b, dim=-1, eps=1e-6)

    @staticmethod
    def _mp_cos_maxpool(v1: torch.Tensor, v2: torch.Tensor, mask2: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """Maxpooling-matching across all steps j of v2: (B, L1, D), (B, L2, D) -> (B, L1, P)."""
        # Project to (B, P, L, D) and normalize along D
        a = F.normalize(v1.unsqueeze(1) * W.view(1, W.size(0), 1, W.size(1)), dim=-1, eps=1e-6)
        b = F.normalize(v2.unsqueeze(1) * W.view(1, W.size(0), 1, W.size(1)), dim=-1, eps=1e-6)
        # sim: (B, P, L1, L2)
        sim = torch.matmul(a, b.transpose(-1, -2))
        sim = sim.masked_fill(mask2.view(mask2.size(0), 1, 1, mask2.size(1)) < 0.5, -1e4)
        out = sim.max(dim=-1).values.transpose(1, 2)  # (B, L1, P)
        return out

    def _match_one_dir(
        self,
        h1: torch.Tensor,
        h2: torch.Tensor,
        mask2: torch.Tensor,
        W_full: torch.Tensor,
        W_max: torch.Tensor,
        W_att: torch.Tensor,
        W_maxatt: torch.Tensor,
        is_fw: bool,
    ) -> torch.Tensor:
        # 1. Full matching against final step (last valid for fw, step 0 for bw)
        if is_fw:
            h2_end = last_valid_step(h2, mask2).unsqueeze(1).expand(-1, h1.size(1), -1)
        else:
            h2_end = h2[:, 0:1, :].expand(-1, h1.size(1), -1)
        m_full = self._mp_cos_pair(h1, h2_end, W_full)

        # 2. Maxpooling matching
        m_max = self._mp_cos_maxpool(h1, h2, mask2, W_max)

        # Cosine similarity matrix for Attentive & Max-Attentive matching
        h1_n = F.normalize(h1, dim=-1, eps=1e-6)
        h2_n = F.normalize(h2, dim=-1, eps=1e-6)
        cos_mat = torch.bmm(h1_n, h2_n.transpose(1, 2))  # (B, L1, L2)

        # 3. Attentive matching (masked softmax weights)
        att_w = masked_softmax(cos_mat, mask2.unsqueeze(1), dim=-1)
        h2_mean = torch.bmm(att_w, h2)
        m_att = self._mp_cos_pair(h1, h2_mean, W_att)

        # 4. Max-Attentive matching
        cos_masked = cos_mat.masked_fill(mask2.unsqueeze(1) < 0.5, -1e4)
        best_j = cos_masked.argmax(dim=-1)  # (B, L1)
        h2_best = h2.gather(1, best_j.unsqueeze(-1).expand(-1, -1, h2.size(-1)))
        m_maxatt = self._mp_cos_pair(h1, h2_best, W_maxatt)

        return torch.cat([m_full, m_max, m_att, m_maxatt], dim=-1)

    def _match_side(self, h1_fw, h1_bw, h2_fw, h2_bw, mask1, mask2) -> torch.Tensor:
        m_fw = self._match_one_dir(
            h1_fw, h2_fw, mask2, self.W_full_fw, self.W_max_fw, self.W_att_fw, self.W_maxatt_fw, is_fw=True
        )
        m_bw = self._match_one_dir(
            h1_bw, h2_bw, mask2, self.W_full_bw, self.W_max_bw, self.W_att_bw, self.W_maxatt_bw, is_fw=False
        )
        return torch.cat([m_fw, m_bw], dim=-1) * mask1.unsqueeze(-1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        q_mask, r_mask = batch["q_mask"], batch["r_mask"]
        hq, _ = self.ctx_lstm(self.drop(self.emb(batch["q_ids"])))
        hr, _ = self.ctx_lstm(self.drop(self.emb(batch["r_ids"])))
        hq = hq * q_mask.unsqueeze(-1)
        hr = hr * r_mask.unsqueeze(-1)

        hq_fw, hq_bw = hq[:, :, : self.hidden], hq[:, :, self.hidden :]
        hr_fw, hr_bw = hr[:, :, : self.hidden], hr[:, :, self.hidden :]

        # Bilateral matching: Q -> R and R -> Q
        mq = self._match_side(hq_fw, hq_bw, hr_fw, hr_bw, q_mask, r_mask)
        mr = self._match_side(hr_fw, hr_bw, hq_fw, hq_bw, r_mask, q_mask)

        aq, _ = self.agg_lstm(self.drop(mq))
        ar, _ = self.agg_lstm(self.drop(mr))

        vec = torch.cat(
            [
                last_valid_step(aq[:, :, : self.hidden], q_mask),
                aq[:, 0, self.hidden :],
                last_valid_step(ar[:, :, : self.hidden], r_mask),
                ar[:, 0, self.hidden :],
            ],
            dim=-1,
        )
        return self.head(vec).squeeze(-1)


# ---------------------------------------------------------------------------
# ENC04: ARC-II Early 2D Interaction Grid Convolution (Hu et al., NeurIPS 2014)
# ---------------------------------------------------------------------------


class ARC2Model(nn.Module):
    """ENC04: Early phrase-pair 2D interaction grid + 2D Conv/Pool (Hu et al., NeurIPS 2014)."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, c1: int = 16, c2: int = 24):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        # Exact factorization of Layer-1 1D phrase-pair concatenation [e^q_{i:i+3}; e^r_{j:j+3}]
        self.conv_q1 = nn.Conv1d(embed_dim, c1, kernel_size=3, padding=1, bias=False)
        self.conv_r1 = nn.Conv1d(embed_dim, c1, kernel_size=3, padding=1, bias=False)
        self.bias1 = nn.Parameter(torch.zeros(1, c1, 1, 1))

        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.pool2 = nn.AdaptiveMaxPool2d((4, 4))
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(c2 * 16, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        q_mask, r_mask = batch["q_mask"], batch["r_mask"]
        q_e = (self.emb(batch["q_ids"]) * q_mask.unsqueeze(-1)).transpose(1, 2)  # (B, D, L_q)
        r_e = (self.emb(batch["r_ids"]) * r_mask.unsqueeze(-1)).transpose(1, 2)  # (B, D, L_r)

        # Layer 1: early 2D interaction grid Z^{(1)}[c, i, j] = ReLU(W_q q_win + W_r r_win + b)
        zq = self.conv_q1(q_e).unsqueeze(3)  # (B, C1, L_q, 1)
        zr = self.conv_r1(r_e).unsqueeze(2)  # (B, C1, 1, L_r)
        grid_mask = q_mask.unsqueeze(1).unsqueeze(3) * r_mask.unsqueeze(1).unsqueeze(2)
        z1 = F.relu(zq + zr + self.bias1) * grid_mask

        z = self.pool1(z1)
        z = F.relu(self.conv2(z))
        z = self.pool2(z).flatten(1)
        return self.head(z).squeeze(-1)


# ---------------------------------------------------------------------------
# ENC05: DCNN Dynamic k-Max Pooling CNN (Kalchbrenner et al., ACL 2014)
# ---------------------------------------------------------------------------


def dynamic_kmax_pool1d(x: torch.Tensor, k: int) -> torch.Tensor:
    """Order-preserving k-max pooling along time dim (B, C, L) -> (B, C, k)."""
    L = x.size(-1)
    if L < k:
        x = F.pad(x, (0, k - L), value=-1e4)
    _, top_idx = torch.topk(x, k=k, dim=-1, largest=True, sorted=False)
    sorted_idx, _ = torch.sort(top_idx, dim=-1)  # preserves left-to-right relative order!
    return torch.gather(x, dim=-1, index=sorted_idx)


class DCNNModel(nn.Module):
    """ENC05: Wide 1D Conv + Folding + Order-Preserving Dynamic k-Max Pooling (Kalchbrenner 2014)."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, k_top: int = 4):
        super().__init__()
        self.k_top = k_top
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        # Wide convolutions: padding = kernel_size - 1
        self.conv1 = nn.Conv1d(embed_dim, 32, kernel_size=5, padding=4)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=2)
        feat_dim = 16 * k_top  # 64 per sentence
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(feat_dim * 4, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def _encode_one(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = (self.emb(ids) * mask.unsqueeze(-1)).transpose(1, 2)  # (B, D, L)
        L = x.size(-1)
        # Layer 1: Wide conv -> Folding (sum adjacent feature rows) -> dynamic k1-max pool -> tanh
        h1 = self.conv1(x)  # (B, 32, L + 4)
        h1 = h1.view(h1.size(0), 16, 2, h1.size(-1)).sum(dim=2)  # Folding: (B, 16, L+4)
        k1 = max(self.k_top, math.ceil(0.5 * L))
        h1 = torch.tanh(dynamic_kmax_pool1d(h1, k1))

        # Layer 2: Wide conv -> Folding -> k_top-max pool -> tanh
        h2 = self.conv2(h1)  # (B, 32, k1 + 2)
        h2 = h2.view(h2.size(0), 16, 2, h2.size(-1)).sum(dim=2)  # Folding: (B, 16, k1+2)
        h2 = torch.tanh(dynamic_kmax_pool1d(h2, self.k_top))
        return h2.flatten(1)  # (B, 64)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        hq = self._encode_one(batch["q_ids"], batch["q_mask"])
        hr = self._encode_one(batch["r_ids"], batch["r_mask"])
        pair = torch.cat([hq, hr, torch.abs(hq - hr), hq * hr], dim=-1)
        return self.head(pair).squeeze(-1)


# ---------------------------------------------------------------------------
# ENC06: TextCNN Max-Over-Time CNN (Kim, EMNLP 2014)
# ---------------------------------------------------------------------------


class TextCNNModel(nn.Module):
    """ENC06: Multi-width (h=2,3,4) 1D CNN with global max-over-time pooling (Kim, EMNLP 2014)."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, n_filters: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, n_filters, kernel_size=h) for h in (2, 3, 4)])
        sent_dim = n_filters * 3  # 48
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(sent_dim * 4, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def _encode_one(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = (self.emb(ids) * mask.unsqueeze(-1)).transpose(1, 2)  # (B, D, L)
        outs = []
        for conv in self.convs:
            # Pad short sequences if needed (L_r=32 >= 4 always true, kept safe)
            c = F.relu(conv(x))  # (B, F, L - h + 1)
            outs.append(c.max(dim=-1).values)
        return torch.cat(outs, dim=-1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        hq = self._encode_one(batch["q_ids"], batch["q_mask"])
        hr = self._encode_one(batch["r_ids"], batch["r_mask"])
        pair = torch.cat([hq, hr, torch.abs(hq - hr), hq * hr], dim=-1)
        return self.head(pair).squeeze(-1)


# ---------------------------------------------------------------------------
# ENC07: Skip-Connection Deep Averaging Network (Iyyer et al., ACL 2015)
# ---------------------------------------------------------------------------


class SkipDANModel(nn.Module):
    """ENC07: Word-dropout unordered averaging + residual skip MLP (Iyyer et al., ACL 2015 + skip)."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, word_drop: float = 0.2, hidden: int = 64):
        super().__init__()
        self.word_drop = word_drop
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.in_proj = nn.Linear(embed_dim * 4, hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(hidden, 1)

    def _word_drop_avg(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        e = self.emb(ids)
        if self.training and self.word_drop > 0.0:
            keep = (torch.rand_like(mask) >= self.word_drop).float() * mask
            # Guarantee at least 1 token survives per sequence
            empty = (keep.sum(dim=1, keepdim=True) < 0.5).float()
            eff_mask = keep * (1.0 - empty) + mask * empty
        else:
            eff_mask = mask
        return masked_mean(e, eff_mask)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        vq = self._word_drop_avg(batch["q_ids"], batch["q_mask"])
        vr = self._word_drop_avg(batch["r_ids"], batch["r_mask"])
        h = F.relu(self.in_proj(torch.cat([vq, vr, torch.abs(vq - vr), vq * vr], dim=-1)))
        # Residual skip connections preserving linear bag-of-words signal alongside deep composition
        h = h + self.drop(F.relu(self.fc1(h)))
        h = h + self.drop(F.relu(self.fc2(h)))
        return self.out(h).squeeze(-1)


# ---------------------------------------------------------------------------
# ENC08: fastText Low-Rank Word N-Gram Averaging (Joulin et al., EACL 2017)
# ---------------------------------------------------------------------------


class FastTextModel(nn.Module):
    """ENC08: Pure linear low-rank bottleneck over hashed word 1-3-grams (Joulin et al., EACL 2017 Eq. 1)."""

    def __init__(self, n_buckets: int = FASTTEXT_BUCKETS, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.emb = nn.Embedding(n_buckets, embed_dim)
        nn.init.uniform_(self.emb.weight, -0.1, 0.1)
        self.drop = nn.Dropout(0.15)
        self.linear = nn.Linear(embed_dim, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        e = self.emb(batch["ft_ids"])
        avg = masked_mean(e, batch["ft_mask"])
        return self.linear(self.drop(avg)).squeeze(-1)


# ---------------------------------------------------------------------------
# ENC09: DRMM Histogram Match Kernel (Guo et al., CIKM 2016)
# ---------------------------------------------------------------------------


class DRMMModel(nn.Module):
    """ENC09: Frozen PPMI log-count similarity histogram + per-term MLP + TV/IDF gating (Guo 2016)."""

    def __init__(self, ppmi_embeddings: np.ndarray, n_bins: int = 11, hidden: int = 16):
        super().__init__()
        emb_tensor = torch.tensor(ppmi_embeddings, dtype=torch.float32)
        # Strictly FROZEN embeddings per Guo 2016 (non-differentiable histogram)
        self.emb = nn.Embedding.from_pretrained(emb_tensor, freeze=True, padding_idx=PAD_ID)
        embed_dim = ppmi_embeddings.shape[1]
        self.term_mlp = nn.Sequential(
            nn.Linear(n_bins, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        # Term gating network: Term-Vector projection + IDF weight
        self.gate_tv = nn.Linear(embed_dim, 1, bias=False)
        self.gate_idf = nn.Parameter(torch.tensor(1.0))
        self.out_bias = nn.Parameter(torch.zeros(1))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        r_mask = batch["r_mask"]
        hist = batch["drmm_hist"]  # (B, L_r, 11)
        term_scores = self.term_mlp(hist).squeeze(-1)  # (B, L_r)

        r_emb = self.emb(batch["r_ids"])  # frozen
        gate_logits = self.gate_tv(r_emb).squeeze(-1) + self.gate_idf * batch["r_idf"]
        gates = masked_softmax(gate_logits, r_mask, dim=-1)  # (B, L_r)

        return (gates * term_scores).sum(dim=-1) + self.out_bias


# ---------------------------------------------------------------------------
# ENC10: K-NRM Differentiable Gaussian Kernel Pooling (Xiong et al., SIGIR 2017)
# ---------------------------------------------------------------------------


class KNRMModel(nn.Module):
    """ENC10: End-to-end differentiable K=11 Gaussian RBF kernel pooling (Xiong et al., SIGIR 2017)."""

    def __init__(self, ppmi_embeddings: np.ndarray):
        super().__init__()
        emb_tensor = torch.tensor(ppmi_embeddings, dtype=torch.float32)
        # Trainable embeddings initialized from the exact same sgd_fit-PPMI space as DRMM
        self.emb = nn.Embedding.from_pretrained(emb_tensor.clone(), freeze=False, padding_idx=PAD_ID)
        mus = torch.tensor([1.0, 0.9, 0.7, 0.5, 0.3, 0.1, -0.1, -0.3, -0.5, -0.7, -0.9], dtype=torch.float32)
        sigmas = torch.tensor([1e-3] + [0.1] * 10, dtype=torch.float32)
        self.register_buffer("mus", mus.view(1, 1, 1, -1))
        self.register_buffer("sigmas", sigmas.view(1, 1, 1, -1))
        self.letor = nn.Linear(len(mus), 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        q_mask, r_mask = batch["q_mask"], batch["r_mask"]
        e_q = F.normalize(self.emb(batch["q_ids"]), dim=-1, eps=1e-6)  # (B, L_q, D)
        e_r = F.normalize(self.emb(batch["r_ids"]), dim=-1, eps=1e-6)  # (B, L_r, D)

        # Translation matrix M_rq (B, L_r, L_q), with OOV exact raw-token match pinned to 1.0
        sim = torch.bmm(e_r, e_q.transpose(1, 2)).clamp(-1.0, 0.999)
        exact_rq = batch["exact_qr"].transpose(1, 2)  # (B, L_r, L_q)
        sim = sim * (1.0 - exact_rq) + 1.0 * exact_rq

        # Differentiable Gaussian RBF kernels: (B, L_r, L_q, K)
        diff = sim.unsqueeze(-1) - self.mus
        k_val = torch.exp(-0.5 * (diff / self.sigmas).pow(2))
        k_val = k_val * q_mask.unsqueeze(1).unsqueeze(-1)

        # Soft-TF log-sum pooling per reply term, summed over valid reply terms
        soft_tf = k_val.sum(dim=2).clamp(min=1e-6)  # (B, L_r, K)
        phi = (torch.log(soft_tf) * r_mask.unsqueeze(-1)).sum(dim=1)  # (B, K)
        # Scale gently by reply length normalization? Exact Xiong Eq. 3 sums over query terms;
        # scale by 1/10 keeps gradients well-conditioned with AdamW lr=2e-3 without altering rank.
        return self.letor(phi / 10.0).squeeze(-1)


# ---------------------------------------------------------------------------
# ENC11: DUET Local + Distributed (Mitra et al., WWW 2017) + Explicit Ablations
# ---------------------------------------------------------------------------


class DuetLocalTower(nn.Module):
    """Exact binary token match matrix X_L (OOV-safe) -> Conv1D -> tanh -> dense (Mitra 2017 Fig. 2)."""

    def __init__(self, l_r: int = MAX_R_LEN, hidden: int = 32):
        super().__init__()
        self.conv = nn.Conv1d(l_r, hidden, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(4)
        self.mlp = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        # exact_qr: (B, L_q, L_r) -> transpose to (B, L_r, L_q) so Conv1d spans all L_r per Q window
        x_l = batch["exact_qr"].transpose(1, 2)
        h = torch.tanh(self.conv(x_l))
        h = self.pool(h).flatten(1)
        return self.mlp(h).squeeze(-1)


class DuetDistTower(nn.Module):
    """Distributed char-trigram (n-graph) tower with Q/R Conv1D + Hadamard interaction (Mitra 2017)."""

    def __init__(self, n_char_buckets: int = DUET_CHAR_BUCKETS, embed_dim: int = EMBED_DIM, hidden: int = 32):
        super().__init__()
        self.char_emb = nn.Embedding(n_char_buckets, embed_dim)
        self.q_conv = nn.Conv1d(embed_dim, hidden, kernel_size=3, padding=1)
        self.q_proj = nn.Linear(hidden, hidden)

        self.r_conv1 = nn.Conv1d(embed_dim, hidden, kernel_size=3, padding=1)
        self.r_pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.r_conv2 = nn.Conv1d(hidden, hidden, kernel_size=1)

        self.joint_pool = nn.AdaptiveMaxPool1d(4)
        self.mlp = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def _embed_ngraphs(self, char_idx: torch.Tensor, char_len: torch.Tensor) -> torch.Tensor:
        # char_idx: (B, L, M), char_len: (B, L)
        B, L, M = char_idx.shape
        ar = torch.arange(M, device=char_idx.device).view(1, 1, M)
        m = (ar < char_len.unsqueeze(-1)).float()
        e = self.char_emb(char_idx) * m.unsqueeze(-1)
        return e.sum(dim=2) / char_len.unsqueeze(-1).clamp(min=1.0)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        q_e = (self._embed_ngraphs(batch["q_char_idx"], batch["q_char_len"]) * batch["q_mask"].unsqueeze(-1)).transpose(1, 2)
        r_e = (self._embed_ngraphs(batch["r_char_idx"], batch["r_char_len"]) * batch["r_mask"].unsqueeze(-1)).transpose(1, 2)

        hq = torch.tanh(self.q_conv(q_e))
        # Masked max over Q time steps
        hq = hq.masked_fill(batch["q_mask"].unsqueeze(1) < 0.5, -1e4).max(dim=-1).values
        hq = torch.tanh(self.q_proj(hq))  # (B, H)

        hr = torch.tanh(self.r_conv1(r_e))
        hr = self.r_pool(hr)
        hr = torch.tanh(self.r_conv2(hr))  # (B, H, L_r // 2)

        # Element-wise Hadamard interaction h_q * H_r (Mitra 2017 Eq. 2)
        inter = hr * hq.unsqueeze(-1)
        pooled = self.joint_pool(inter).flatten(1)
        return self.mlp(pooled).squeeze(-1)


class DUETModel(nn.Module):
    """ENC11: Joint DUET (mode='joint') plus explicit ablations ('local_only', 'dist_only')."""

    def __init__(self, mode: str = "joint"):
        super().__init__()
        assert mode in ("joint", "local_only", "dist_only")
        self.mode = mode
        self.local_tower = DuetLocalTower() if mode in ("joint", "local_only") else None
        self.dist_tower = DuetDistTower() if mode in ("joint", "dist_only") else None

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.mode == "local_only":
            return self.local_tower(batch)
        if self.mode == "dist_only":
            return self.dist_tower(batch)
        return self.local_tower(batch) + self.dist_tower(batch)


# ---------------------------------------------------------------------------
# ENC12: SMN Sequential Matching Network (Wu et al., ACL 2017)
# ---------------------------------------------------------------------------


class SMNModel(nn.Module):
    """ENC12: Multi-turn utterance-response 2-channel CNN + turn-level GRU (Wu et al., ACL 2017)."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, gru_hidden: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.utt_gru = nn.GRU(embed_dim, gru_hidden, batch_first=True)
        self.A = nn.Parameter(torch.empty(gru_hidden, gru_hidden))
        nn.init.xavier_uniform_(self.A)

        self.conv2d = nn.Conv2d(2, 8, kernel_size=3, padding=1)
        self.pool2d = nn.MaxPool2d(kernel_size=4, stride=4)  # 32x32 -> 8x8
        self.match_proj = nn.Linear(8 * 8 * 8, 32)

        self.turn_gru = nn.GRU(32, 32, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        u_ids = batch["u_ids"]          # (B, T, L_u=32)
        u_mask = batch["u_mask"]        # (B, T, L_u)
        t_mask = batch["u_turn_mask"]   # (B, T)
        r_ids = batch["r_ids"]          # (B, L_r=32)
        r_mask = batch["r_mask"]        # (B, L_r)

        B, T, Lu = u_ids.shape
        Lr = r_ids.size(1)

        # Reply word & GRU segment representations
        e_r = self.emb(r_ids) * r_mask.unsqueeze(-1)  # (B, Lr, D)
        h_r, _ = self.utt_gru(e_r)
        h_r = h_r * r_mask.unsqueeze(-1)  # (B, Lr, H)

        # Flatten B*T turns for vectorized word & GRU segment encoding
        u_flat = u_ids.view(B * T, Lu)
        um_flat = u_mask.view(B * T, Lu)
        e_u = self.emb(u_flat) * um_flat.unsqueeze(-1)  # (B*T, Lu, D)
        h_u, _ = self.utt_gru(e_u)
        h_u = h_u * um_flat.unsqueeze(-1)  # (B*T, Lu, H)

        e_r_rep = e_r.unsqueeze(1).expand(-1, T, -1, -1).reshape(B * T, Lr, -1)
        h_r_rep = h_r.unsqueeze(1).expand(-1, T, -1, -1).reshape(B * T, Lr, -1)
        rm_rep = r_mask.unsqueeze(1).expand(-1, T, -1).reshape(B * T, Lr)

        pair_mask = um_flat.unsqueeze(2) * rm_rep.unsqueeze(1)  # (B*T, Lu, Lr)

        # Channel 1: word-level matching M1; Channel 2: segment-level bilinear matching M2
        m1 = torch.bmm(e_u, e_r_rep.transpose(1, 2)) / math.sqrt(e_u.size(-1))
        m2 = torch.bmm(torch.matmul(h_u, self.A), h_r_rep.transpose(1, 2)) / math.sqrt(h_u.size(-1))
        img = torch.stack([m1 * pair_mask, m2 * pair_mask], dim=1)  # (B*T, 2, 32, 32)

        feat = self.pool2d(F.relu(self.conv2d(img))).flatten(1)  # (B*T, 512)
        v_t = torch.tanh(self.match_proj(feat)).view(B, T, 32)
        v_t = v_t * t_mask.unsqueeze(-1)

        # Sequential turn-level GRU accumulation (turns right-aligned so index -1 is final Q)
        out_seq, _ = self.turn_gru(v_t)
        h_final = out_seq[:, -1, :]
        return self.head(h_final).squeeze(-1)


def build_model(name: str, vocab_size: int, ppmi_embeddings: np.ndarray) -> nn.Module:
    if name == "C3_reply_only_mlp_matched":
        return ReplyOnlyMLPControl(vocab_size)
    if name in ("C4_pair_concat_mlp_matched", "C0_null_shuffled_labels"):
        return PairConcatMLPControl(vocab_size)
    if name == "ENC01_parikh_decomp_attn":
        return ParikhDecomposableAttention(vocab_size)
    if name == "ENC02_esim":
        return ESIMModel(vocab_size)
    if name == "ENC03_bimpm":
        return BiMPMModel(vocab_size)
    if name == "ENC04_arc2":
        return ARC2Model(vocab_size)
    if name == "ENC05_dcnn_kmax":
        return DCNNModel(vocab_size)
    if name == "ENC06_textcnn":
        return TextCNNModel(vocab_size)
    if name == "ENC07_skip_dan":
        return SkipDANModel(vocab_size)
    if name == "ENC08_fasttext":
        return FastTextModel()
    if name == "ENC09_drmm":
        return DRMMModel(ppmi_embeddings)
    if name == "ENC10_knrm":
        return KNRMModel(ppmi_embeddings)
    if name == "ENC11_duet_joint":
        return DUETModel(mode="joint")
    if name == "ENC11a_duet_local":
        return DUETModel(mode="local_only")
    if name == "ENC11b_duet_dist":
        return DUETModel(mode="dist_only")
    if name == "ENC12_smn":
        return SMNModel(vocab_size)
    raise ValueError(f"Unknown model name: {name}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}
