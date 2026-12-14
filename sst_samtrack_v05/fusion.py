"""Prediction-side residual fusion; spatial grids are unchanged."""
import torch
from torch import nn
import torch.nn.functional as F


class PredictionFusion(nn.Module):
    def __init__(self, mode='weighted', spectral_dim=128, local_refine=False):
        super().__init__()
        if mode not in ('weighted', 'concat_residual'):
            raise ValueError('unsupported v0.5 fusion mode')
        self.mode = mode
        if mode == 'concat_residual':
            self.track_norm = nn.LayerNorm(512)
            self.spectral_norm = nn.LayerNorm(spectral_dim)
            self.spectral_project = nn.Linear(spectral_dim, 128)
            self.project = nn.Sequential(nn.Linear(2 * 512 + 128, 256), nn.GELU(),
                                         nn.Linear(256, 512))
            self.eta = nn.Parameter(torch.tensor(.01))
        self.local = (nn.Sequential(nn.Conv2d(512, 512, 3, padding=1, groups=512),
                                    nn.GELU(), nn.Conv2d(512, 512, 1))
                      if local_refine else None)
        self.local_eta = nn.Parameter(torch.tensor(.01)) if local_refine else None

    def forward(self, base, groups, spectral):
        if (groups.ndim != 5 or groups.shape[2:] != (2, 256, 512) or
                base.shape != groups.shape[:2] + (256, 512) or
                spectral.shape != groups.shape[:2] + (256, 128)):
            raise ValueError('v0.5 fusion tensor contract mismatch')
        result = base
        if self.mode == 'concat_residual':
            joined = torch.cat((self.track_norm(groups[:, :, 0]),
                                self.track_norm(groups[:, :, 1]),
                                self.spectral_project(self.spectral_norm(spectral))), -1)
            result = result + self.eta * self.project(joined)
        if self.local is not None:
            b, t, n, d = result.shape
            grid = result.reshape(b * t, 16, 16, d).permute(0, 3, 1, 2)
            result = (grid + self.local_eta * self.local(grid)).flatten(2).transpose(1, 2)
            result = result.reshape(b, t, n, d)
        return result


class LateGroupFusion(nn.Module):
    def __init__(self, spectral_dim=128):
        super().__init__()
        self.group_norm = nn.LayerNorm(512)
        self.spectral_norm = nn.LayerNorm(spectral_dim)
        self.spectral_project = nn.Linear(spectral_dim, 128)
        self.gate = nn.Sequential(nn.Linear(512 + spectral_dim, 128), nn.GELU(),
                                  nn.Linear(128, 512), nn.Sigmoid())
        self.project = nn.Sequential(nn.Linear(1152, 256), nn.GELU(), nn.Linear(256, 512))
        self.eta = nn.Parameter(torch.tensor(.01))

    def forward(self, base, groups, spectral, delta):
        if groups.shape != delta.shape or groups.shape[2:] != (2, 256, 512):
            raise ValueError('late group/delta contract mismatch')
        condition = torch.cat((groups, spectral[:, :, None].expand(*groups.shape[:3], 256, 128)), -1)
        enhanced = groups + self.gate(condition) * delta
        joined = torch.cat((self.group_norm(enhanced[:, :, 0]),
                            self.group_norm(enhanced[:, :, 1]),
                            self.spectral_project(self.spectral_norm(spectral))), -1)
        return base + self.eta * self.project(joined)
