"""Synchronized bidirectional HiViT/ViPT prompt and conditional group fusion."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class StageBSSI(nn.Module):
    def __init__(self, track_dim=512, vit_dim=768, spectral_dim=128, bottleneck=16,
                 reverse=True):
        super().__init__()
        self.reverse_enabled = reverse
        self.track_norm = nn.LayerNorm(track_dim)
        self.spectral_norm = nn.LayerNorm(spectral_dim)
        self.vit_norm = nn.LayerNorm(vit_dim)
        self.q = nn.Linear(track_dim, bottleneck)
        self.k = nn.Linear(track_dim, bottleneck)
        self.v = nn.Linear(spectral_dim, bottleneck)
        self.out = nn.Linear(bottleneck, track_dim)
        self.alpha = nn.Parameter(torch.tensor(.01))
        if reverse:
            self.reverse_q = nn.Linear(vit_dim, bottleneck)
            self.reverse_k = nn.Linear(track_dim, bottleneck)
            self.reverse_v = nn.Linear(track_dim, bottleneck)
            self.reverse_out = nn.Linear(bottleneck, vit_dim)
            self.beta = nn.Parameter(torch.tensor(.01))
        self.scale = bottleneck ** -.5

    def forward(self, grouped_track, shared_spectral, vit_tokens):
        if (grouped_track.ndim != 4 or grouped_track.shape[0] != shared_spectral.shape[0] or
                grouped_track.shape[2] != shared_spectral.shape[1] or
                vit_tokens.shape[:2] != shared_spectral.shape[:2]):
            raise ValueError("BSSI grouped tracking/spectral token layout differs")
        visual = self.track_norm(grouped_track)
        spectral = self.spectral_norm(shared_spectral)
        attention = (self.q(visual) @ self.k(visual).transpose(-1, -2) * self.scale).softmax(-1)
        updated = grouped_track + self.alpha * self.out(attention @ self.v(spectral)[:, None])
        if self.reverse_enabled:
            # All groups are read from the same spectral snapshot. Only one
            # group-aggregated reverse update is made per Z/X pair.
            pooled = self.track_norm(updated.mean(1))
            reverse = (self.reverse_q(self.vit_norm(vit_tokens)) @
                       self.reverse_k(pooled).transpose(-1, -2) * self.scale).softmax(-1)
            vit_tokens = vit_tokens + self.beta * self.reverse_out(reverse @ self.reverse_v(pooled))
        return updated, vit_tokens


class NonlinearGroupFusion(nn.Module):
    def __init__(self, track_dim=512, spectral_dim=128, query_dim=128):
        super().__init__()
        self.track_norm = nn.LayerNorm(track_dim)
        self.track = nn.Linear(track_dim, track_dim)
        self.spectral = nn.Linear(spectral_dim, track_dim)
        self.query = nn.Linear(query_dim, track_dim)
        self.score = nn.Linear(track_dim, 1)
        self.residual = nn.Linear(spectral_dim, track_dim)
        self.residual_scale = nn.Parameter(torch.tensor(.01))

    def forward(self, groups, spectral, query):
        if (groups.ndim != 5 or spectral.shape != (groups.shape[0], groups.shape[1],
                                                  groups.shape[3], self.spectral.in_features) or
                query.shape != (groups.shape[0], self.query.in_features)):
            raise ValueError("conditional group-fusion contract mismatch")
        hidden = (self.track(self.track_norm(groups)) +
                  self.spectral(spectral)[:, :, None] +
                  self.query(query)[:, None, None, None])
        weights = self.score(F.gelu(hidden)).softmax(2)
        fused = (weights * groups).sum(2) + self.residual_scale * self.residual(spectral)
        return fused, spectral, weights
