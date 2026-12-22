"""E3 paired hard band ranking with a continuous self-expression learning path.

The mechanism follows the local CSSTrack BandSelection's paired template/search
attention, shared sorting and off-diagonal spectral reconstruction.  This is
an independent mask-aware implementation for mixed 15/16/25-band batches.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


class PairBandSelector(nn.Module):
    """Return one ordered band index set shared by each template/search pair."""

    def __init__(self, groups=2, c_max=25, embedding_dim=32):
        super().__init__()
        if groups not in (2, 3) or c_max < 3 * (groups + 1):
            raise ValueError('selector requires 2 or 3 HiViT groups and enough bands')
        self.groups, self.c_max = groups, c_max
        self.project = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, embedding_dim))
        self.paired_attention = nn.MultiheadAttention(embedding_dim, 8, batch_first=True)
        self.context_projection = nn.Linear(embedding_dim, 128)
        self.context_scale = nn.Parameter(torch.tensor(.01))

    def forward(self, template, search, band_mask):
        b, c, _, _ = template.shape
        if (search.ndim != 4 or search.shape[:2] != (b, c) or c != self.c_max or
                band_mask.shape != (b, c) or band_mask.dtype != torch.bool):
            raise ValueError('paired band selector input contract mismatch')
        minimum = 3 * (self.groups + 1)
        if (band_mask.sum(-1) < minimum).any():
            raise ValueError('too few valid bands for requested hard grouping')
        safe_template = torch.where(band_mask[:, :, None, None], template,
                                    torch.zeros_like(template))
        safe_search = torch.where(band_mask[:, :, None, None], search,
                                  torch.zeros_like(search))
        if not torch.isfinite(safe_template).all() or not torch.isfinite(safe_search).all():
            raise ValueError('nonfinite valid native band')
        z = self.project(F.adaptive_avg_pool2d(safe_template, (4, 4)).flatten(2))
        x = self.project(F.adaptive_avg_pool2d(safe_search, (4, 4)).flatten(2))
        observed, _ = self.paired_attention(x, z, z,
                                             key_padding_mask=~band_mask,
                                             need_weights=False)
        observed = F.relu(observed).masked_fill(~band_mask[..., None], 0)
        relation = observed @ observed.transpose(-1, -2) / math.sqrt(observed.shape[-1])
        identity = torch.eye(c, device=template.device, dtype=torch.bool)[None]
        legal = band_mask[:, :, None] & band_mask[:, None, :] & ~identity
        relation = relation.masked_fill(~legal, torch.finfo(relation.dtype).min)
        weights = relation.softmax(-1).masked_fill(~legal, 0)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        importance = (weights * observed.norm(dim=-1)[:, None]).sum(-1)
        importance = importance.masked_fill(~band_mask, torch.finfo(importance.dtype).min)
        indices = importance.topk(minimum, dim=-1).indices.reshape(b, self.groups + 1, 3)
        if not band_mask.gather(1, indices.flatten(1)).all():
            raise AssertionError('selector returned invalid padded band')
        z_pixels = F.adaptive_avg_pool2d(safe_template, (8, 8)).flatten(2)
        x_pixels = F.adaptive_avg_pool2d(safe_search, (8, 8)).flatten(2)
        legal_query = band_mask[:, :, None]
        denominator = (band_mask.sum(-1).float() * 64).clamp_min(1)
        loss_z = (((weights @ z_pixels - z_pixels).square() * legal_query).sum((1, 2)) /
                  denominator)
        loss_x = (((weights @ x_pixels - x_pixels).square() * legal_query).sum((1, 2)) /
                  denominator)
        cg_loss = .5 * (loss_z + loss_x).mean()
        importance_soft = importance.softmax(-1).masked_fill(~band_mask, 0)
        context = (importance_soft[..., None] * observed).sum(1)
        context = self.context_scale * self.context_projection(context)
        return indices, context, cg_loss

    @staticmethod
    def gather_pair(template, search, indices):
        """Gather the same ordered native band IDs from both members of a pair."""
        b, total_groups, slots = indices.shape
        if slots != 3 or template.shape[0] != b or search.shape[0] != b:
            raise ValueError('pair gather input contract mismatch')
        flat = indices.flatten(1)
        z_index = flat[:, :, None, None].expand(b, -1, *template.shape[-2:])
        x_index = flat[:, :, None, None].expand(b, -1, *search.shape[-2:])
        z = template.gather(1, z_index).reshape(b, total_groups, 3, *template.shape[-2:])
        x = search.gather(1, x_index).reshape(b, total_groups, 3, *search.shape[-2:])
        return z, x
