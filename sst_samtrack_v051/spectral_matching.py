"""E2 dense multi-part template/search spectral correspondence."""
import torch
from torch import nn


class DensePartSpectralMatcher(nn.Module):
    """Learn K template parts, then recover spectral content at all 256 search sites."""

    def __init__(self, spectral_dim=128, parts=4, heads=4):
        super().__init__()
        if parts < 1 or spectral_dim % heads:
            raise ValueError('invalid dense spectral matcher dimensions')
        self.parts = parts
        self.part_queries = nn.Parameter(torch.randn(parts, spectral_dim) * .02)
        self.template_position = nn.Parameter(torch.zeros(64, spectral_dim))
        self.search_position = nn.Parameter(torch.zeros(256, spectral_dim))
        self.template_norm = nn.LayerNorm(spectral_dim)
        self.search_norm = nn.LayerNorm(spectral_dim)
        self.part_attention = nn.MultiheadAttention(spectral_dim, heads, batch_first=True)
        self.match_attention = nn.MultiheadAttention(spectral_dim, heads, batch_first=True)
        self.content_norm = nn.LayerNorm(spectral_dim)
        self.visual_out = nn.Linear(spectral_dim, 512)
        self.logit = nn.Linear(spectral_dim, 1)
        self.eta = nn.Parameter(torch.tensor(.01))

    def forward(self, feature, template_spectral, search_spectral, return_content=False):
        b, t, n, d = search_spectral.shape
        if (n != 256 or d != self.search_norm.normalized_shape[0] or
                template_spectral.shape != (b, t, 64, d) or
                feature.shape != (b, t, 256, 512)):
            raise ValueError('dense spectral matcher tensor contract mismatch')
        template = self.template_norm(template_spectral.reshape(b * t, 64, d))
        template = template + self.template_position[None]
        queries = self.part_queries[None].expand(b * t, -1, -1)
        parts, _ = self.part_attention(queries, template, template, need_weights=False)
        search = self.search_norm(search_spectral.reshape(b * t, 256, d))
        search = search + self.search_position[None]
        content, _ = self.match_attention(search, parts, parts, need_weights=False)
        content = self.content_norm(content)
        logits = self.logit(content).reshape(b, t, 256)
        guided = feature + self.eta * self.visual_out(content).reshape(b, t, 256, 512)
        if return_content:
            return guided, logits, content.reshape(b, t, 256, d)
        return guided, logits
