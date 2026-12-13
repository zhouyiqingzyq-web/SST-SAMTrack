"""Spectral-conditioned adaptation of frozen SAM2 FPN spatial tokens."""
from __future__ import annotations

import math

import torch
from torch import nn


class SpectralConditionedFoundationAdapter(nn.Module):
    """Use native-spectrum queries to reorganize SAM spatial prior values."""

    def __init__(self, spectral_dim=128, sam_dim=256, inner_dim=64,
                 init_scale=.01):
        super().__init__()
        if min(spectral_dim, sam_dim, inner_dim) <= 0 or not math.isfinite(init_scale):
            raise ValueError("SCFA dimensions and initial scale must be finite and valid")
        self.spectral_dim = spectral_dim
        self.sam_dim = sam_dim
        self.inner_dim = inner_dim
        self.spectral_norm = nn.LayerNorm(spectral_dim)
        self.sam_norm = nn.LayerNorm(sam_dim)
        self.q = nn.Linear(spectral_dim, inner_dim)
        # A shared key bias adds the same logit offset to every key and is
        # removed exactly by softmax; keeping it creates a dead parameter.
        self.k = nn.Linear(sam_dim, inner_dim, bias=False)
        self.v = nn.Linear(sam_dim, inner_dim)
        self.out = nn.Linear(inner_dim, sam_dim)
        self.alpha = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, spectral, sam_prior, return_attention=False):
        if (spectral.ndim != 3 or sam_prior.ndim != 3 or
                spectral.shape[:2] != sam_prior.shape[:2] or
                spectral.shape[-1] != self.spectral_dim or
                sam_prior.shape[-1] != self.sam_dim or
                spectral.shape[1] == 0):
            raise ValueError("SCFA spectral/SAM token contract mismatch")
        if not torch.isfinite(spectral).all() or not torch.isfinite(sam_prior).all():
            raise ValueError("SCFA received nonfinite spectral or SAM tokens")
        q = self.q(self.spectral_norm(spectral))
        p = self.sam_norm(sam_prior)
        k = self.k(p)
        v = self.v(p)
        # The enclosing model may use AMP; explicitly disable it for the
        # attention matrix and its reduction, then return to projection dtype.
        with torch.autocast(device_type=q.device.type, enabled=False):
            attention = ((q.float() @ k.float().transpose(-1, -2)) /
                         math.sqrt(self.inner_dim)).softmax(-1)
            retrieved = attention @ v.float()
        prompt = self.out(retrieved.to(v.dtype))
        adapted = sam_prior + self.alpha.to(prompt.dtype) * prompt
        if not torch.isfinite(adapted).all():
            raise ValueError("SCFA produced nonfinite adapted SAM tokens")
        return (adapted, attention) if return_attention else adapted
