"""P2 dynamic real-band selection with two independent correlation heads."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class NSRAOutput:
    hivit_indices: torch.Tensor
    sam_indices: torch.Tensor
    hivit_template: torch.Tensor
    hivit_search: torch.Tensor
    sam_template: torch.Tensor
    sam_search: torch.Tensor
    hivit_context_z: torch.Tensor
    hivit_context_x: torch.Tensor
    sam_context_z: torch.Tensor
    sam_context_x: torch.Tensor
    cg_loss: torch.Tensor


class SpectralCorrelation(nn.Module):
    def __init__(self, dim=32, heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, z, x, valid):
        attended, _ = self.attn(x, z, z, key_padding_mask=~valid, need_weights=False)
        u = F.relu(self.norm(attended))
        relation = u @ u.transpose(1, 2)
        c = valid.shape[1]
        pair_valid = valid[:, :, None] & valid[:, None, :]
        pair_valid = pair_valid & ~torch.eye(c, dtype=torch.bool, device=valid.device)[None]
        relation = relation.masked_fill(~pair_valid, 0)
        relation = relation / relation.amax((1, 2), keepdim=True).clamp_min(1e-6)
        scores = relation.sum(-1) / pair_valid.sum(-1).clamp_min(1)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        # Self-expression and continuous patch mixing use a row-normalized
        # relation; ranking retains the pre-row-normalization information.
        relation = relation / relation.sum(-1, keepdim=True).clamp_min(1e-6)
        return relation, scores


class DynamicBandSelector(nn.Module):
    def __init__(self, c_max=25, descriptor_dim=32, context_dim=128):
        super().__init__()
        self.c_max = c_max
        self.descriptor = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(8 * 4 * 4, descriptor_dim), nn.LayerNorm(descriptor_dim))
        self.band_embed = nn.Embedding(c_max, descriptor_dim)
        self.domain_embed = nn.Embedding(3, descriptor_dim)
        self.hivit = SpectralCorrelation(descriptor_dim)
        self.sam = SpectralCorrelation(descriptor_dim)
        self.band_patch = nn.Conv2d(1, descriptor_dim, 1)
        self.hivit_context = nn.Linear(descriptor_dim, context_dim)
        self.sam_context = nn.Linear(descriptor_dim, context_dim)

    def _validate(self, z, x, mask, domain):
        if (z.ndim != 4 or x.ndim != 4 or z.shape[0] != x.shape[0] or
                z.shape[1] != self.c_max or x.shape[1] != self.c_max or
                mask.shape != z.shape[:2] or domain.shape != (z.shape[0],)):
            raise ValueError('NSRA image/mask/domain shape mismatch')
        if (mask.sum(-1) < 9).any():
            raise ValueError('NSRA requires at least nine valid bands per sample')
        if domain.dtype != torch.long or (domain < 0).any() or (domain >= 3).any():
            raise ValueError('NSRA domain must be 0, 1 or 2')

    def _tokens(self, image, mask, domain):
        b, c, h, w = image.shape
        cleaned = torch.where(mask[:, :, None, None], image, torch.zeros_like(image))
        if not torch.isfinite(cleaned).all():
            raise ValueError('nonfinite valid native band')
        desc = self.descriptor(cleaned.reshape(b*c, 1, h, w)).reshape(b, c, -1)
        index = torch.arange(c, device=image.device)
        desc = desc + self.band_embed(index)[None] + self.domain_embed(domain)[:, None]
        desc = desc.masked_fill(~mask[..., None], 0)
        if h % 16 or w % 16:
            raise ValueError('NSRA images must align to stride 16')
        spatial = F.adaptive_avg_pool2d(cleaned.reshape(b*c, 1, h, w), (h//16, w//16))
        patch = self.band_patch(spatial).flatten(2).transpose(1, 2).reshape(b, c, (h//16)*(w//16), -1)
        return desc, patch.masked_fill(~mask[:, :, None, None], 0)

    @staticmethod
    def _gather(image, index):
        b, c, h, w = image.shape
        g, k = index.shape[1:]
        return torch.gather(image[:, None].expand(-1, g, -1, -1, -1), 2,
                            index[..., None, None].expand(-1, -1, -1, h, w))

    @staticmethod
    def _context(relation, patches, mask, projection):
        mixed = torch.einsum('bij,bjnd->bind', relation, patches)
        pooled = (mixed * mask[:, :, None, None]).sum(1) / mask.sum(1)[:, None, None]
        return projection(pooled)

    @staticmethod
    def _cg(relation, z, x, mask):
        valid = mask[..., None]
        denominator = valid.sum().clamp_min(1) * z.shape[-1]
        z_recon = relation @ z
        x_recon = relation @ x
        return (((z_recon - z).square() + (x_recon - x).square()) * valid).sum() / (2 * denominator)

    def forward(self, template, search, mask, domain):
        self._validate(template, search, mask, domain)
        mask = mask.bool()
        z_clean = torch.where(mask[:, :, None, None], template, torch.zeros_like(template))
        x_clean = torch.where(mask[:, :, None, None], search, torch.zeros_like(search))
        z_desc, z_patch = self._tokens(z_clean, mask, domain)
        x_desc, x_patch = self._tokens(x_clean, mask, domain)
        rh, sh = self.hivit(z_desc, x_desc, mask)
        rs, ss = self.sam(z_desc, x_desc, mask)
        hi = torch.argsort(sh, dim=-1, descending=True, stable=True)[:, :9].reshape(-1, 3, 3)
        si = torch.argsort(ss, dim=-1, descending=True, stable=True)[:, :3]
        if not mask.gather(1, hi.flatten(1)).all() or not mask.gather(1, si).all():
            raise AssertionError('NSRA selected invalid padding band')
        cg = (self._cg(rh, z_desc, x_desc, mask) + self._cg(rs, z_desc, x_desc, mask)) / 2
        return NSRAOutput(hi, si,
            self._gather(z_clean, hi), self._gather(x_clean, hi),
            self._gather(z_clean, si[:, None])[:, 0],
            self._gather(x_clean, si[:, None])[:, 0],
            self._context(rh, z_patch, mask, self.hivit_context),
            self._context(rh, x_patch, mask, self.hivit_context),
            self._context(rs, z_patch, mask, self.sam_context),
            self._context(rs, x_patch, mask, self.sam_context), cg)
