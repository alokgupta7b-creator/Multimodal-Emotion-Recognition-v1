"""Production-portable temporal pooling & multi-head attention classifier heads for WavLM SER."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from speech_emotion.model.label_mapping import NUM_MELD_CLASSES


class AttentiveStatsPool(nn.Module):
    """Multi-head attentive statistics pooling preserving 1536-dim embedding contract."""

    def __init__(self, d_in: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.attn = nn.Sequential(nn.Linear(d_in, 128), nn.Tanh(), nn.Linear(128, num_heads))
        self.out_proj = nn.Linear(d_in * 2 * num_heads, 1536) if num_heads > 1 or d_in != 768 else nn.Identity()

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.attn(h).masked_fill(~mask.unsqueeze(-1), -1e4)  # (B, T, H)
        w = torch.softmax(scores, dim=1)  # (B, T, H)
        mu = torch.einsum("bth,btd->bhd", w, h)  # (B, H, D)
        diff2 = (h.unsqueeze(2) - mu.unsqueeze(1)) ** 2  # (B, T, H, D)
        sd = torch.sqrt(torch.einsum("bth,bthd->bhd", w, diff2).clamp(min=1e-7))
        cat = torch.cat([mu, sd], dim=-1).reshape(h.size(0), -1)
        return self.out_proj(cat)  # (B, 1536)


class TemporalSERModel(nn.Module):
    """Temporal modeling head (MHA / BiGRU / TCN / ASP) over WavLM frame sequences."""

    def __init__(
        self,
        arch: str,
        n_layers: int = 4,
        d_raw: int = 768,
        d_model: int = 256,
        acoustic_dim: int = 36,
        dropout: float = 0.35,
        time_mask_prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.time_mask_prob = float(time_mask_prob)
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.layer_norm = nn.LayerNorm(d_raw)
        self.in_drop = nn.Dropout(dropout * 0.5)

        if arch == "asp_only":
            self.pool = AttentiveStatsPool(d_raw, num_heads=4)
            self.emb_dim = 1536
        elif arch in ("mha_asp", "transformer2_asp"):
            n_tf = 2 if arch == "transformer2_asp" else 1
            self.proj = nn.Sequential(nn.Linear(d_raw, d_model), nn.GELU())
            enc_l = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=dropout * 0.7, batch_first=True, activation="gelu"
            )
            self.temporal = nn.TransformerEncoder(enc_l, num_layers=n_tf)
            self.pool = AttentiveStatsPool(d_model, num_heads=4)
        elif arch == "bigru_asp":
            self.proj = nn.Sequential(nn.Linear(d_raw, d_model), nn.GELU())
            self.gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout * 0.5)
            self.pool = AttentiveStatsPool(d_model, num_heads=4)
        elif arch == "ms_tcn_mha":
            self.proj = nn.Sequential(nn.Linear(d_raw, d_model), nn.GELU())
            self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, dilation=1)
            self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2)
            self.conv4 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=4)
            self.conv_fuse = nn.Sequential(nn.Linear(d_model * 3, d_model), nn.LayerNorm(d_model), nn.GELU())
            enc_l = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=dropout * 0.7, batch_first=True, activation="gelu"
            )
            self.temporal = nn.TransformerEncoder(enc_l, num_layers=1)
            self.pool = AttentiveStatsPool(d_model, num_heads=4)
        elif arch == "bigru_multiscale":
            self.proj = nn.Sequential(nn.Linear(d_raw, d_model), nn.GELU())
            self.gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout * 0.5)
            self.pool = AttentiveStatsPool(d_model, num_heads=4)
            self.ms_proj = nn.Linear(d_model * 3 + 1536, 1536)
        else:
            raise ValueError(f"Unknown arch: {arch}")

        self.head_drop = nn.Dropout(dropout)
        self.ssl_cls = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, NUM_MELD_CLASSES))
        self.ac_cls = nn.Sequential(nn.LayerNorm(acoustic_dim), nn.Dropout(0.4), nn.Linear(acoustic_dim, 64), nn.GELU(), nn.Linear(64, NUM_MELD_CLASSES))
        self.ac_alpha = nn.Parameter(torch.tensor(0.25))

    def forward(self, frames: torch.Tensor, mask: torch.Tensor, acoustic: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w = torch.softmax(self.layer_logits, dim=0)
        x = torch.einsum("l,btld->btd", w, frames)
        x = self.in_drop(self.layer_norm(x))

        if self.training and self.time_mask_prob > 0.0 and x.size(1) > 12:
            keep = (torch.rand((x.size(0), x.size(1), 1), device=x.device) > self.time_mask_prob).float()
            x = x * keep

        if self.arch == "asp_only":
            emb_1536 = self.pool(x, mask)
        elif self.arch in ("mha_asp", "transformer2_asp"):
            h = self.proj(x)
            h = self.temporal(h, src_key_padding_mask=~mask)
            emb_1536 = self.pool(h, mask)
        elif self.arch == "bigru_asp":
            h = self.proj(x)
            h_out, _ = self.gru(h)
            h = h + h_out * mask.unsqueeze(-1).float()
            emb_1536 = self.pool(h, mask)
        elif self.arch == "ms_tcn_mha":
            h = self.proj(x)
            hc = h.transpose(1, 2)
            m_t = mask.unsqueeze(1).float()
            c = torch.cat([F.gelu(self.conv1(hc * m_t)), F.gelu(self.conv2(hc * m_t)), F.gelu(self.conv4(hc * m_t))], dim=1).transpose(1, 2)
            h = h + self.conv_fuse(c)
            h = self.temporal(h, src_key_padding_mask=~mask)
            emb_1536 = self.pool(h, mask)
        elif self.arch == "bigru_multiscale":
            h0 = self.proj(x)
            h_g, _ = self.gru(h0)
            h = h0 + h_g * mask.unsqueeze(-1).float()
            asp = self.pool(h, mask)
            t_max = h.size(1)
            mid = torch.clamp(mask.sum(dim=1) // 2, min=1)
            ar = torch.arange(t_max, device=h.device).unsqueeze(0)
            m1 = ((ar < mid.unsqueeze(1)) & mask).unsqueeze(-1).float()
            m2 = ((ar >= mid.unsqueeze(1)) & mask).unsqueeze(-1).float()
            mean1 = (h * m1).sum(1) / m1.sum(1).clamp(min=1.0)
            mean2 = (h * m2).sum(1) / m2.sum(1).clamp(min=1.0)
            h_max = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
            emb_1536 = self.ms_proj(torch.cat([asp, mean1, mean2, h_max], dim=-1))

        logits = self.ssl_cls(self.head_drop(emb_1536)) + self.ac_alpha.clamp(0.0, 1.0) * self.ac_cls(acoustic)
        return logits, emb_1536


class R2SupConHead(nn.Module):
    """Inference-portable mirror of `RepBreakthroughNet` (`R2_hard_neg_supcon`).

    Matches parameter names identically to `R2_hard_neg_supcon.pt` for zero-drift loading
    inside `SSLSpeechPredictor` (`is_hybrid_v3_2`) without any training/script dependencies.
    """

    def __init__(
        self,
        d_model: int = 256,
        acoustic_dim: int = 36,
        dropout: float = 0.38,
        use_prototypes: bool = True,
    ) -> None:
        super().__init__()
        self.use_prototypes = bool(use_prototypes)

        self.w13_logits = nn.Parameter(torch.zeros(13))
        self.norm13 = nn.LayerNorm(1536)
        self.proj13 = nn.Sequential(
            nn.Dropout(dropout * 0.7),
            nn.Linear(1536, 512),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(512, 1536),
        )

        self.frame_norm = nn.LayerNorm(768)
        self.in_drop = nn.Dropout(dropout * 0.5)
        self.frame_proj = nn.Sequential(nn.Linear(768, d_model), nn.GELU())
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        enc_l = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=dropout * 0.65,
            batch_first=True,
            activation="gelu",
        )
        self.tf = nn.TransformerEncoder(enc_l, num_layers=1)
        self.asp = AttentiveStatsPool(d_model, num_heads=4)

        self.ac_norm = nn.LayerNorm(acoustic_dim)
        self.ac_mlp = nn.Sequential(nn.Dropout(0.35), nn.Linear(acoustic_dim, 64), nn.GELU())
        self.ac_head = nn.Linear(64, NUM_MELD_CLASSES)
        self.branch_mix = nn.Parameter(torch.tensor(0.2))
        self.emb_norm = nn.LayerNorm(1536)

        self.drop = nn.Dropout(dropout)
        self.metric_proj = nn.Sequential(nn.Linear(1536, 256), nn.GELU(), nn.Linear(256, 192))
        self.lin_head = nn.Linear(1536, NUM_MELD_CLASSES)
        self.prototypes = nn.Parameter(torch.randn(NUM_MELD_CLASSES, 192) * 0.08)
        self.proto_scale = nn.Parameter(torch.tensor(12.0))
        self.proto_alpha = nn.Parameter(torch.tensor(0.5))
        self.ac_alpha = nn.Parameter(torch.tensor(0.2))

    def forward(
        self,
        x13: torch.Tensor,
        frames12: torch.Tensor,
        mask12: torch.Tensor,
        ac_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w13 = torch.softmax(self.w13_logits, dim=0)
        u13 = torch.einsum("l,bld->bd", w13, x13)
        u13_n = self.norm13(u13)
        emb13 = u13_n + 0.5 * self.proj13(u13_n)

        xf = self.in_drop(self.frame_norm(frames12))
        h = self.frame_proj(xf)
        hg, _ = self.gru(h)
        h = h + hg * mask12.unsqueeze(-1).float()
        h = self.tf(h, src_key_padding_mask=~mask12)
        emb_t = self.asp(h, mask12)

        alpha_b = torch.sigmoid(self.branch_mix)
        emb_1536 = self.emb_norm(alpha_b * emb13 + (1.0 - alpha_b) * emb_t)

        z_drop = self.drop(emb_1536)
        proj = F.normalize(self.metric_proj(z_drop), dim=-1)
        proto_n = F.normalize(self.prototypes, dim=-1)
        logits_proto = self.proto_scale.clamp(4.0, 26.0) * (proj @ proto_n.t())
        ac_h = self.ac_mlp(self.ac_norm(ac_norm))
        logits = self.lin_head(z_drop) + self.ac_alpha * self.ac_head(ac_h)
        if self.use_prototypes:
            logits = logits + self.proto_alpha * logits_proto
        return logits, emb_1536
