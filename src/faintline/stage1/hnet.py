"""Stage 1: Temporal H-Net residual and variance refiner.

Port of `TemporalHNetRefiner` (train_ch_tess_v4.py). Initialised to an exact identity
(bg_hat = 0, log_var = 0), so an untrained model reproduces the classical physics baseline.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

T_WIN = 128  # temporal window (frames) used in training
PATCH = 16  # spatial patch size used in training


class TemporalHNetRefiner(nn.Module):
    """Refines an already-whitened (unit-sigma) TESS cube.

    Inputs to forward():
        w:          (B, T, P, P) whitened residuals
        static_med: (B, P, P) static median image
        valid:      (B, P, P) 1 where the pixel is usable
        telem:      (B, T, 8) per-frame telemetry
    Returns bg_hat (B, T, P, P), log_var (B, T, P, P), ratio_loss (scalar), kept_fraction (float).
    """

    def __init__(self, d_model: int = 256, target_n: float = 4.0):
        super().__init__()
        self.target_n = target_n
        self.sp_enc = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 64, 3, padding=1),
            nn.GELU(),
        )
        self.to_tok = nn.Linear(64 + 8, d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.main_net = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=8,
                dim_feedforward=d_model * 4,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=4,
        )
        self.t_proj = nn.Linear(d_model + 8, 64)
        self.sp_dec = nn.Sequential(
            nn.Conv2d(64 + 64 + 2, 64, 3, padding=1),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 2, 1),
        )
        nn.init.zeros_(self.sp_dec[-1].weight)  # exact identity at initialisation
        nn.init.zeros_(self.sp_dec[-1].bias)

    def forward(self, w: torch.Tensor, static_med: torch.Tensor, valid: torch.Tensor, telem: torch.Tensor):
        B, T, H, W = w.shape
        m_feat = torch.log1p(static_med.clamp_min(0.0) / 50.0)[:, None].expand(B, T, H, W)
        v_feat = valid[:, None].expand(B, T, H, W)
        sp_in = torch.stack([w, m_feat, v_feat], dim=2).reshape(B * T, 3, H, W)
        sp_h = self.sp_enc(sp_in).reshape(B, T, 64, H, W)

        # Temporal dynamic chunking over time (H-Net style)
        pooled = sp_h.mean(dim=(-2, -1))
        tok = self.to_tok(torch.cat([pooled, telem], dim=-1))
        q = F.normalize(self.wq(tok), dim=-1)
        k = F.normalize(self.wk(tok), dim=-1)
        cos_sim = (q[:, 1:] * k[:, :-1]).sum(dim=-1)
        p_t = torch.cat([torch.ones(B, 1, device=tok.device), 0.5 * (1.0 - cos_sim)], dim=1).clamp(1e-4, 1 - 1e-4)
        b_hard = (p_t >= 0.5).float()
        b_ste = b_hard + (p_t - p_t.detach())  # straight-through estimator
        F_rate, G_rate, N = b_hard.mean(), p_t.mean(), self.target_n
        ratio_loss = (N / (N - 1.0)) * ((N - 1.0) * F_rate * G_rate + (1.0 - F_rate) * (1.0 - G_rate))

        z_main = self.main_net(tok * b_ste[..., None])
        z_bar_list = [z_main[:, 0]]
        for t in range(1, T):
            pt = p_t[:, t : t + 1]
            z_bar_list.append(pt * z_main[:, t] + (1.0 - pt) * z_bar_list[-1])
        z_bar = torch.stack(z_bar_list, dim=1)

        # Blind-spot temporal average: frames with |t' - t| <= 4 excluded, so a moving object cannot leak in
        idx = torch.arange(T, device=w.device)
        blind = (idx[:, None] - idx[None, :]).abs() >= 5
        bw = blind.float() / blind.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        sp_blind = torch.einsum("tu,buchw->btchw", bw, sp_h)

        t_ctx = self.t_proj(torch.cat([z_bar, telem], dim=-1))[:, :, :, None, None].expand(B, T, 64, H, W)
        dec_in = torch.cat([sp_blind, t_ctx, m_feat[:, :, None], v_feat[:, :, None]], dim=2)
        out = self.sp_dec(dec_in.reshape(B * T, 130, H, W)).reshape(B, T, 2, H, W)
        bg_hat = out[:, :, 0].clamp(-3.0, 3.0)
        log_var = out[:, :, 1].clamp(-2.5, 4.0)
        return bg_hat, log_var, ratio_loss, float(F_rate.item())
