"""CSSTrack style, single-relation dynamic selection for native HOT bands.

The three projections retain the original 1x1-convolution channel order.  A
mixed batch is partitioned by its number of valid bands, projected, and then
restored to its original order.  Physical band indices are never reordered.
"""
import torch
from torch import nn
import torch.nn.functional as F

from sst_samtrack_v06.nsra import NSRAOutput


class CSSDynamicBandSelector(nn.Module):
    def __init__(self, c_max=25, dim=32, heads=8, context_dim=128):
        super().__init__()
        if c_max != 25 or dim != 32 or heads != 8:
            raise ValueError('v0.6.1 CSSTrack projection contract is C=25, D=32, heads=8')
        self.c_max = c_max
        self.projections = nn.ModuleDict({str(c): nn.Conv2d(c, c * dim, 1)
                                          for c in (15, 16, 25)})
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.mhsa = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.band_patch = nn.Conv2d(1, dim, 1)
        self.hivit_context = nn.Linear(dim, context_dim)
        self.sam_context = nn.Linear(dim, context_dim)

    @staticmethod
    def _gather(image, indices):
        b, _, h, w = image.shape
        g, k = indices.shape[1:]
        return image[:, None].expand(-1, g, -1, -1, -1).gather(
            2, indices[..., None, None].expand(b, g, k, h, w))

    def _patches(self, image, mask):
        b, c, h, w = image.shape
        if h % 16 or w % 16:
            raise ValueError('native image height/width must align to stride 16')
        cleaned = torch.where(mask[..., None, None], image, 0)
        spatial = F.adaptive_avg_pool2d(cleaned.reshape(b*c, 1, h, w), (h//16, w//16))
        patch = self.band_patch(spatial).flatten(2).transpose(1, 2)
        return patch.reshape(b, c, (h//16)*(w//16), -1).masked_fill(
            ~mask[:, :, None, None], 0)

    @staticmethod
    def _native_cg(relation, z, x, mask):
        """Per-image, valid-band normalized self-expression MSE."""
        losses = []
        for image in (z, x):
            b, c = image.shape[:2]
            flat = torch.where(mask[..., None, None], image, 0).reshape(b, c, -1)
            recon = relation.bmm(flat)
            scale = flat.abs().amax((1, 2), keepdim=True).clamp_min(1e-6)
            difference = ((recon / scale - flat / scale) * mask[..., None]).square()
            losses.append((difference.sum((1, 2)) /
                           (mask.sum(1) * flat.shape[-1])).mean())
        return losses[0] + losses[1]

    def forward(self, template, search, band_mask, domain):
        if (template.ndim != 4 or search.ndim != 4 or
                template.shape[:2] != search.shape[:2] or
                template.shape[1] != self.c_max or
                band_mask.shape != template.shape[:2] or
                domain.shape != (template.shape[0],)):
            raise ValueError('CSS selector image/mask/domain shape mismatch')
        if domain.dtype != torch.long or not torch.isin(domain, domain.new_tensor([0, 1, 2])).all():
            raise ValueError('domain IDs must be 0, 1 or 2')
        mask = band_mask.bool()
        counts = mask.sum(1)
        if not torch.isin(counts, counts.new_tensor([15, 16, 25])).all():
            raise ValueError('valid native band count must be 15, 16 or 25')
        z = torch.where(mask[..., None, None], template, 0)
        x = torch.where(mask[..., None, None], search, 0)
        if not torch.isfinite(z).all() or not torch.isfinite(x).all():
            raise ValueError('nonfinite valid native band')
        b = z.shape[0]
        relation = z.new_zeros(b, self.c_max, self.c_max)
        scores = z.new_full((b, self.c_max), torch.finfo(z.dtype).min)
        physical = torch.arange(self.c_max, device=z.device)[None].expand(b, -1)
        for count in (15, 16, 25):
            rows = (counts == count).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            # Stable partition retains the original physical order even when
            # a sensor's valid bands are not represented by a prefix mask.
            ids = physical[rows].masked_fill(~mask[rows], self.c_max).sort(1).values[:, :count]
            def project(image):
                compact = image[rows].gather(1, ids[..., None, None].expand(
                    -1, -1, *image.shape[-2:]))
                # Conv1x1(GAP(image)) == GAP(Conv1x1(image)), including bias.
                return self.projections[str(count)](self.avgpool(compact)).reshape(
                    rows.numel(), 32, count).transpose(1, 2)
            z_tokens, x_tokens = project(z), project(x)
            attended, _ = self.mhsa(x_tokens, z_tokens, z_tokens, need_weights=False)
            u = F.relu(attended)
            gram = u @ u.transpose(-1, -2)
            diagonal = torch.eye(count, dtype=torch.bool, device=z.device)[None]
            gram = gram.masked_fill(diagonal, 0)
            gram = gram / gram.amax((1, 2), keepdim=True).clamp_min(1e-6)
            ranking = gram.sum(-1) / (count - 1)
            row_relation = gram / gram.sum(-1, keepdim=True).clamp_min(1e-6)
            batch_ids = rows[:, None, None].expand(-1, count, count)
            relation = relation.index_put((batch_ids, ids[:, :, None].expand_as(batch_ids),
                                            ids[:, None, :].expand_as(batch_ids)), row_relation)
            scores = scores.index_copy(0, rows, scores[rows].scatter(1, ids, ranking))
        order = torch.argsort(scores, dim=-1, descending=True, stable=True)
        groups = order[:, :12].reshape(b, 4, 3)
        if not mask.gather(1, groups.flatten(1)).all():
            raise AssertionError('selected invalid padding band')
        hivit_indices, sam_indices = groups[:, :3], groups[:, 3]
        z_patch, x_patch = self._patches(z, mask), self._patches(x, mask)
        def context(patches, projection):
            mixed = torch.einsum('bij,bjnd->bind', relation, patches)
            pooled = (mixed * mask[:, :, None, None]).sum(1) / counts[:, None, None]
            return projection(pooled)
        return NSRAOutput(
            hivit_indices, sam_indices,
            self._gather(z, hivit_indices), self._gather(x, hivit_indices),
            self._gather(z, sam_indices[:, None])[:, 0],
            self._gather(x, sam_indices[:, None])[:, 0],
            context(z_patch, self.hivit_context), context(x_patch, self.hivit_context),
            context(z_patch, self.sam_context), context(x_patch, self.sam_context),
            self._native_cg(relation, z, x, mask))
