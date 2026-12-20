"""Telescope world model: predicts the noise of every pixel and frame from the star field and a latent telescope state.

Parts
  state      transformer over per-frame tile summaries; also trained to predict its own latent at hidden frames
  response   scene-conditioned spatial patterns, amplitudes solved per frame by ridge regression
  local      scene-conditioned predictors from a pixel's surroundings, never touching the matched-filter core
  variance   log-variance per pixel and frame from scene, state and surrounding energy. It never looks at the pixels
             an object there would light up: otherwise it learns to turn down anything bright, TNOs included

Every subtraction is linear in the data once scene and state are fixed, so a faint object keeps its flux and the loss
can measure how much survives. Output layers start at zero: the untrained model IS the PCA + weighting baseline.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from faintline.models.world.features import N_SCENE, N_TOK, TILE, _tiles, blind_energy


class World(nn.Module):
    def __init__(self, d: int = 96, ds: int = 24, n_resp: int = 8, n_loc: int = 6, depth: int = 4, parts: str = "rlv"):
        super().__init__()
        self.parts = parts
        self.embed = nn.Linear(N_TOK, d)
        self.freq = nn.Parameter(torch.randn(d // 2) * 0.5)
        self.mask = nn.Parameter(torch.zeros(d))
        self.trunk = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True),
            depth,
            enable_nested_tensor=False,
        )
        self.predictor = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        c = 48
        self.scene = nn.Sequential(
            nn.Conv2d(N_SCENE, c, 5, padding=2),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv2d(c, ds, 1),
        )
        self.resp = nn.Conv2d(ds, n_resp, 1)
        self.resp_gate = nn.Parameter(torch.zeros(()))
        self.k_space = nn.Parameter(torch.randn(n_loc, 1, 5, 9, 9) * 0.02)
        self.k_time = nn.Parameter(torch.randn(n_loc, 1, 49, 1, 1) * 0.02)
        g = torch.arange(-4, 5).float()
        self.register_buffer("m_space", ((g[:, None] ** 2 + g[None] ** 2) >= 9).float()[None, None, None])
        self.register_buffer("m_time", (torch.arange(-24, 25).abs() >= 10).float()[None, None, :, None, None])
        self.loc = nn.Conv2d(ds, 2 * n_loc, 1)
        self.v_scene, self.v_state, self.v_loc = nn.Conv2d(ds, 32, 1), nn.Linear(d, 32), nn.Linear(3, 32)
        self.v_out = nn.Sequential(nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        for m in (self.loc, self.v_out[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def state(self, tok: torch.Tensor, hide: torch.Tensor | None = None) -> torch.Tensor:
        """(N, T, N_TOK) -> latent telescope state (N, T, d)."""
        h = self.embed(tok)
        if hide is not None:
            h = torch.where(hide[..., None], self.mask.expand_as(h), h)
        ph = tok[..., -2:-1] * 160 * self.freq
        return self.trunk(h + torch.cat([ph.sin(), ph.cos()], -1))

    def clean(self, r: torch.Tensor, phi: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
        """Linear noise subtraction on (B, L, H, W); H and W are multiples of TILE."""
        out = r
        if "l" in self.parts:
            x, a = r[:, None], self.loc(phi)[:, :, None]
            n = a.shape[1] // 2
            p = F.conv3d(x, self.k_space * self.m_space, padding=(2, 4, 4))
            out = out - (p * a[:, :n]).sum(1)
            p = F.conv3d(x, self.k_time * self.m_time, padding=(24, 0, 0))
            out = out - (p * a[:, n:]).sum(1)
        if "r" in self.parts:
            A = self.resp(phi) * ok[:, None]
            with torch.autocast(r.device.type, enabled=False):
                A = _tiles(A.float(), TILE)  # B K h w P
                A = (A / A.norm(dim=-1, keepdim=True).clamp_min(1e-3)).permute(0, 2, 3, 1, 4)
                y = _tiles(out.float(), TILE).permute(0, 2, 3, 1, 4)  # B h w L P
                G = A @ A.transpose(-1, -2) + 0.05 * torch.eye(A.shape[-2], device=r.device)
                z = torch.linalg.solve(G, A @ y.transpose(-1, -2))
                fit = (z.transpose(-1, -2) @ A).permute(0, 3, 1, 4, 2)  # B L h P w
                B, L, h, _, w = fit.shape
                fit = fit.reshape(B, L, h, TILE, TILE, w).permute(0, 1, 2, 3, 5, 4).reshape(B, L, h * TILE, w * TILE)
            out = out - torch.tanh(self.resp_gate) * fit
        return out * ok[:, None]

    def log_var(self, r, phi, z, lv0, ok):
        """(B, L, H, W). z is (B, h, w, L, d) per tile; lv0 the baseline tile log-variance at full resolution."""
        if "v" not in self.parts:
            return lv0
        s = self.v_state(z).permute(0, 3, 1, 2, 4).repeat_interleave(TILE, 2).repeat_interleave(TILE, 3)
        h = self.v_scene(phi).permute(0, 2, 3, 1)[:, None] + s + self.v_loc(blind_energy(r, ok).movedim(0, -1))
        return lv0 + 3 * torch.tanh(self.v_out(h)[..., 0] / 3)

    def forward(self, r, scene, z, lv0, inj=None):
        """Return cleaned residual, inverse variance and, if given, the injection after the same linear map."""
        ok = scene[:, -1]
        phi = self.scene(scene)
        res = self.clean(r, phi, ok)
        iv = torch.exp(-self.log_var(r, phi, z, lv0, ok).float()).clamp(0.02, 50)
        return res, iv, (None if inj is None else self.clean(inj, phi, ok))

    def dream_loss(self, tok: torch.Tensor) -> torch.Tensor:
        """Predict the latent state at hidden frames from the visible ones (JEPA-style, with a variance floor)."""
        N, T, _ = tok.shape
        hide = torch.zeros(N, T, dtype=torch.bool, device=tok.device)
        for _ in range(3):
            s = torch.randint(0, T - 16, (N, 1), device=tok.device)
            i = torch.arange(T, device=tok.device)[None]
            hide |= (i >= s) & (i < s + 16)
        full = self.state(tok)
        p = self.predictor(self.state(tok, hide))
        std = full.flatten(0, 1).float().var(0).add(1e-4).sqrt()
        return F.smooth_l1_loss(p[hide], full.detach()[hide]) + F.relu(1 - std).mean()
