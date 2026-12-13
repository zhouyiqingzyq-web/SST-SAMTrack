"""Frozen SAM2.1 image encoder as one spatial prior per image."""
from __future__ import annotations

import torch
from torch import nn

from sst_samtrack.backbone import SAM2StageEncoder


class SAMSpatialPrior(nn.Module):
    def __init__(self, root, variant, checkpoint=None):
        super().__init__()
        # Reuse the already audited official Hiera/FPN constructor and strict
        # loading map. Drop the old v0.2 spectral fusion modules entirely.
        encoder = SAM2StageEncoder(root, variant, checkpoint, frozen=True,
                                   bssi=False, stages=())
        self.trunk = encoder.trunk
        self.neck = encoder.neck
        self.load_report = encoder.load_report
        self.register_buffer("pixel_mean", encoder.pixel_mean.clone())
        self.register_buffer("pixel_std", encoder.pixel_std.clone())
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, image, return_grid=False):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("SAM prior requires [B,3,H,W]")
        # Autograd remains enabled so the TCSA SAM projection can learn
        # through frozen Hiera and FPN parameters.
        pyramid, _ = self.neck(self.trunk((image-self.pixel_mean)/self.pixel_std))
        feature = pyramid[2]
        tokens = feature.flatten(2).transpose(1,2)
        return (tokens, feature.shape[-2:]) if return_grid else tokens

    def train(self, mode=True):
        super().train(mode)
        self.trunk.eval()
        self.neck.eval()
        return self


class SAMTrackingInjection(nn.Module):
    def __init__(self, track_dim=512, prior_dim=256, inner=64):
        super().__init__()
        self.q = nn.Linear(track_dim, inner)
        self.k = nn.Linear(prior_dim, inner)
        self.v = nn.Linear(prior_dim, inner)
        self.out = nn.Linear(inner, track_dim)
        self.norm = nn.LayerNorm(track_dim)
        self.alpha = nn.Parameter(torch.tensor(.01))

    def forward(self, joint, prior):
        if joint.shape[0] != prior.shape[0]:
            raise ValueError("SAM prior batch mismatch")
        attention = ((self.q(self.norm(joint)) @ self.k(prior).transpose(-1,-2)) /
                     self.q.out_features ** .5).softmax(-1)
        return joint + self.alpha * self.out(attention @ self.v(prior))
