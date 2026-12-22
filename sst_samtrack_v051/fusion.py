"""Group-count aware E3b counterparts of the v0.5 late group modules."""
import torch
from torch import nn


class TemplateGroupGateG(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups
        self.visual = nn.LayerNorm(512)
        self.spectral = nn.LayerNorm(128)
        self.condition = nn.Linear(128, 128)
        self.group = nn.Embedding(groups, 128)
        self.gate = nn.Sequential(nn.Linear(512 + 128 + 128, 128), nn.GELU(),
                                  nn.Linear(128, 512), nn.Sigmoid())
        self.delta = nn.Linear(128, 512)
        self.eta = nn.Parameter(torch.tensor(.01))

    def forward(self, groups, spectral, condition):
        b, t, g, n, _ = groups.shape
        if g != self.groups or spectral.shape != (b, t, n, 128):
            raise ValueError('group gate group-count contract mismatch')
        contextual = (self.condition(condition)[:, None, None, None] +
                      self.group.weight[None, None, :, None]).expand(b, t, g, n, 128)
        spec = self.spectral(spectral)[:, :, None].expand(b, t, g, n, 128)
        gate = self.gate(torch.cat((self.visual(groups), spec, contextual), -1))
        return groups + self.eta * gate * self.delta(spec)


class LateGroupFusionG(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups
        self.group_norm = nn.LayerNorm(512)
        self.spectral_norm = nn.LayerNorm(128)
        self.spectral_project = nn.Linear(128, 128)
        self.gate = nn.Sequential(nn.Linear(512 + 128, 128), nn.GELU(),
                                  nn.Linear(128, 512), nn.Sigmoid())
        self.project = nn.Sequential(nn.Linear(groups * 512 + 128, 256),
                                     nn.GELU(), nn.Linear(256, 512))
        self.eta = nn.Parameter(torch.tensor(.01))

    def forward(self, base, groups, spectral, delta):
        b, t, g, n, d = groups.shape
        if (g != self.groups or n != 256 or d != 512 or delta.shape != groups.shape or
                spectral.shape != (b, t, n, 128)):
            raise ValueError('late group fusion group-count contract mismatch')
        condition = torch.cat((groups, spectral[:, :, None].expand(b, t, g, n, 128)), -1)
        enhanced = groups + self.gate(condition) * delta
        spatial = self.group_norm(enhanced).permute(0, 1, 3, 2, 4)
        spatial = spatial.reshape(b, t, n, g * 512)
        joined = torch.cat((spatial, self.spectral_project(self.spectral_norm(spectral))), -1)
        return base + self.eta * self.project(joined)
