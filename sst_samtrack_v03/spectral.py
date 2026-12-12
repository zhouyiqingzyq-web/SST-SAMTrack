"""Target-conditioned groups and masked native spectral windows for v0.3."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class SpectralTemplate:
    query: torch.Tensor
    band_valid: torch.Tensor
    group_weights: torch.Tensor
    sam_weights: torch.Tensor | None
    groups: torch.Tensor
    native: torch.Tensor | None
    sam_image: torch.Tensor | None


class NativeSpectralEncoder(nn.Module):
    """DaSSP-inspired Conv3d; no channel sorting precedes this path."""

    def __init__(self, dim=128):
        super().__init__()
        self.patch = nn.Conv3d(1, dim, (3, 16, 16), stride=(1, 16, 16))
        self.window_score = nn.Linear(dim, 1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, image, band_valid):
        b, c, h, w = image.shape
        if h % 16 or w % 16 or c < 3:
            raise ValueError("native spectral patch needs >=3 bands and 16-divisible spatial size")
        window_valid = band_valid.unfold(1, 3, 1).all(-1)
        if not window_valid.any(-1).all():
            raise ValueError("sample has no valid adjacent spectral triplet")
        image = image.masked_fill(~band_valid[:, :, None, None], 0)
        windows = self.patch(image[:, None]).permute(0, 2, 3, 4, 1)
        b, length, gh, gw, dim = windows.shape
        windows = self.norm(windows.reshape(b, length, gh * gw, dim))
        logits = self.window_score(windows).squeeze(-1)
        logits = logits.masked_fill(~window_valid[:, :, None], torch.finfo(logits.dtype).min)
        weight = logits.softmax(1)
        context = (weight[..., None] * windows).sum(1)
        return context, window_valid


class TCSA(nn.Module):
    def __init__(self, c_max=25, groups=3, query_dim=128, spectral_dim=128,
                 use_native=True, use_sam=True, projection_version="smooth_centers"):
        super().__init__()
        if projection_version not in {"uniform", "smooth_centers"}:
            raise ValueError("unknown spectral projection version")
        self.projection_version = projection_version
        self.c_max, self.groups = c_max, groups
        self.query = nn.Sequential(nn.Linear(3 * c_max, query_dim), nn.GELU(),
                                   nn.Linear(query_dim, query_dim))
        self.band_embed = nn.Parameter(torch.randn(c_max, query_dim) * .02)
        self.group_queries = nn.Parameter(torch.randn(groups, 3, query_dim) * .02)
        self.sam_queries = nn.Parameter(torch.randn(3, query_dim) * .02) if use_sam else None
        # Smooth, learnable centers avoid the nearly identical uniform groups
        # observed in the first 200-step Pilot. Positions are normalized by
        # each sample's *valid* band count, so 15/16/25-band inputs share the
        # same initialization semantics. These are spectral basis functions,
        # not confidence thresholds or discrete band selection.
        if projection_version == "smooth_centers":
            group_centers = (torch.arange(groups * 3, dtype=torch.float32) + .5) / (groups * 3)
            sam_centers = torch.tensor([1/6, 1/2, 5/6], dtype=torch.float32)
            self.group_center_logits = nn.Parameter(torch.logit(group_centers.reshape(groups, 3)))
            self.sam_center_logits = nn.Parameter(torch.logit(sam_centers)) if use_sam else None
            self.center_shift = nn.Linear(query_dim, groups * 3)
            nn.init.normal_(self.center_shift.weight, std=.02)
            nn.init.zeros_(self.center_shift.bias)
            self.group_width = .18
        self.native = NativeSpectralEncoder(spectral_dim) if use_native else None

    def encode_template(self, image, box, band_valid):
        if image.ndim != 4 or band_valid.shape != image.shape[:2] or image.shape[1] != self.c_max:
            raise ValueError("template/band mask contract mismatch")
        if not band_valid.bool().any(-1).all():
            raise ValueError("at least one valid band required")
        image = image.masked_fill(~band_valid[:, :, None, None], 0)
        b, c, h, w = image.shape
        yy = (torch.arange(h, device=image.device, dtype=image.dtype) + .5) / h
        xx = (torch.arange(w, device=image.device, dtype=image.dtype) + .5) / w
        spatial = ((xx[None, None, :] >= box[:, 0, None, None]) &
                   (xx[None, None, :] < box[:, 2, None, None]) &
                   (yy[None, :, None] >= box[:, 1, None, None]) &
                   (yy[None, :, None] < box[:, 3, None, None]))
        # Empty boxes and full-frame boxes retain a stable global fallback.
        area = spatial.sum((-1, -2)).clamp_min(1)
        object_mean = (image * spatial[:, None]).sum((-1, -2)) / area[:, None]
        global_mean = image.mean((-1, -2))
        object_mean = torch.where(spatial.any((-1, -2))[:, None], object_mean, global_mean)
        outside = (~spatial)
        background_mean = (image * outside[:, None]).sum((-1, -2)) / outside.sum((-1, -2)).clamp_min(1)[:, None]
        background_mean = torch.where(outside.any((-1, -2))[:, None], background_mean, global_mean)
        q = self.query(torch.cat((object_mean, background_mean, object_mean-background_mean), -1))
        logits = torch.einsum("bkd,cd->bkc", self.group_queries.reshape(1,-1,q.shape[-1]) + q[:,None], self.band_embed)
        logits = logits.reshape(b, self.groups, 3, c) / q.shape[-1] ** .5
        if self.projection_version == "smooth_centers":
            counts = band_valid.sum(-1).clamp_min(2)
            position = torch.arange(c,device=image.device,dtype=image.dtype)[None] / (counts-1)[:,None]
            centers = torch.sigmoid(self.group_center_logits[None] + self.center_shift(q).reshape(b,self.groups,3))
            logits = logits - .5 * ((position[:,None,None] - centers[:,:,:,None]) / self.group_width).square()
        group_weights = logits.masked_fill(~band_valid[:, None, None], torch.finfo(logits.dtype).min).softmax(-1)
        if self.sam_queries is not None:
            sam_logits = torch.einsum("bkd,cd->bkc", self.sam_queries[None] + q[:,None], self.band_embed) / q.shape[-1] ** .5
            if self.projection_version == "smooth_centers":
                sam_centers = torch.sigmoid(self.sam_center_logits)
                sam_logits = sam_logits - .5 * ((position[:,None] - sam_centers[None,:,None]) / self.group_width).square()
            sam_weights = sam_logits.masked_fill(~band_valid[:, None], torch.finfo(sam_logits.dtype).min).softmax(-1)
        else:
            sam_weights = None
        groups = torch.einsum("bgkc,bchw->bgkhw", group_weights, image)
        native = self.native(image, band_valid)[0] if self.native is not None else None
        sam = torch.einsum("bkc,bchw->bkhw", sam_weights, image) if sam_weights is not None else None
        return SpectralTemplate(q, band_valid.clone(), group_weights, sam_weights, groups, native, sam)

    def encode_search(self, image, state, band_valid):
        b, c, h, w = image.shape
        if band_valid.shape != (b,c) or state.group_weights.shape[0] != b:
            raise ValueError("search spectral state/band mask mismatch")
        if not torch.equal(band_valid, state.band_valid):
            raise ValueError("template/search valid-band masks differ")
        image = image.masked_fill(~band_valid[:, :, None, None], 0)
        if (state.group_weights.masked_select(~band_valid[:, None, None].expand_as(state.group_weights)) != 0).any():
            raise ValueError("template/search band validity differs")
        groups = torch.einsum("bgkc,bchw->bgkhw", state.group_weights, image)
        native = self.native(image, band_valid)[0] if self.native is not None else None
        sam = (torch.einsum("bkc,bchw->bkhw", state.sam_weights, image)
               if state.sam_weights is not None else None)
        return groups, native, sam
