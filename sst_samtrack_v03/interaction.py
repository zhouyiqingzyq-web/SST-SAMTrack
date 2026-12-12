"""DaSSP-style forward spectral prompt, reverse update, and group fusion."""
from __future__ import annotations

import torch
from torch import nn


class SpectralPrompt(nn.Module):
    def __init__(self, track_dim=512, spectral_dim=128, bottleneck=16):
        super().__init__()
        self.visual_norm = nn.LayerNorm(track_dim)
        self.spectral_norm = nn.LayerNorm(spectral_dim)
        self.q = nn.Linear(track_dim, bottleneck)
        self.k = nn.Linear(track_dim, bottleneck)
        self.v = nn.Linear(spectral_dim, bottleneck)
        self.out = nn.Linear(bottleneck, track_dim)
        self.sq = nn.Linear(spectral_dim, bottleneck)
        self.sk = nn.Linear(track_dim, bottleneck)
        self.sv = nn.Linear(track_dim, bottleneck)
        self.sout = nn.Linear(bottleneck, spectral_dim)
        self.alpha = nn.Parameter(torch.tensor(.01))
        self.rho = nn.Parameter(torch.tensor(.01))
        self.scale = bottleneck ** -.5

    def forward(self, visual, spectral):
        if visual.shape[:2] != spectral.shape[:2]:
            raise ValueError("prompt requires aligned visual and spectral tokens")
        v = self.visual_norm(visual)
        s = self.spectral_norm(spectral)
        attention = ((self.q(v) @ self.k(v).transpose(-1,-2)) * self.scale).softmax(-1)
        next_visual = visual + self.alpha * self.out(attention @ self.v(s))
        # Reverse spatial-to-spectral path is used by the following prompt or
        # the final native residual, so it is part of the prediction graph.
        next_v = self.visual_norm(next_visual)
        reverse = ((self.sq(s) @ self.sk(next_v).transpose(-1,-2)) * self.scale).softmax(-1)
        next_spectral = spectral + self.rho * self.sout(reverse @ self.sv(next_v))
        return next_visual, next_spectral


class GroupFusion(nn.Module):
    def __init__(self, track_dim=512, spectral_dim=128, query_dim=128):
        super().__init__()
        self.spectral = nn.Linear(spectral_dim, track_dim)
        self.query = nn.Linear(query_dim, track_dim)
        self.group_score = nn.Linear(track_dim, 1)
        self.spectral_scale = nn.Parameter(torch.tensor(.01))

    def forward(self, groups, spectral, query):
        # groups [B,T,G,N,D], spectral [B,T,G,N,Ds].
        context = groups + self.spectral(spectral) + self.query(query)[:,None,None,None]
        weights = self.group_score(context).softmax(2)
        fused = (weights * groups).sum(2) + self.spectral_scale * self.spectral((weights * spectral).sum(2))
        return fused, (weights * spectral).sum(2), weights
