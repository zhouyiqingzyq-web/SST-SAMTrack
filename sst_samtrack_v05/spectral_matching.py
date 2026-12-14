"""Learned feature-space template/search spectral correspondence."""
import torch
from torch import nn
import torch.nn.functional as F


class SpectralMatcher(nn.Module):
    def __init__(self, spectral_dim=128):
        super().__init__()
        self.template_score = nn.Sequential(nn.LayerNorm(spectral_dim),
                                            nn.Linear(spectral_dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.shared_project = nn.Linear(spectral_dim, spectral_dim)
        self.output = nn.Linear(spectral_dim, 512)
        self.eta = nn.Parameter(torch.tensor(.01))

    def forward(self, feature, template_spectral, search_spectral):
        if (template_spectral.shape[:2] != search_spectral.shape[:2] or
                feature.shape[:3] != search_spectral.shape[:3] or
                template_spectral.shape[-1] != search_spectral.shape[-1]):
            raise ValueError('spectral matching layout mismatch')
        attn = self.template_score(template_spectral).float().softmax(-2)
        prototype = (attn.to(template_spectral.dtype) * template_spectral).sum(-2)
        q = F.normalize(self.shared_project(prototype).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.shared_project(search_spectral).float(), dim=-1, eps=1e-6)
        response = (q[:, :, None] * k).sum(-1)
        guided = feature + self.eta * torch.sigmoid(response)[..., None] * self.output(search_spectral)
        return guided, response
