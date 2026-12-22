"""Native spectral windows with target conditioning and per-domain adaptation.

The pseudo-colour projection is inherited from v0.3 TCSA. This module changes
only its native spectral path; no invalid padded band can enter the Conv3D.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from sst_samtrack_v03.spectral import TCSA as LegacyTCSA


@dataclass
class SpectralTemplateV04:
    query: torch.Tensor
    band_valid: torch.Tensor
    group_weights: torch.Tensor
    sam_weights: torch.Tensor | None
    groups: torch.Tensor
    native: torch.Tensor
    sam_image: torch.Tensor | None
    domain: torch.Tensor


class SpectralWindowBlock(nn.Module):
    """MHSA independently over spectral windows at every spatial patch."""

    def __init__(self, dim=128, heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, windows, valid):
        b, length, n, dim = windows.shape
        tokens = windows.permute(0, 2, 1, 3).reshape(b * n, length, dim)
        key_padding = ~valid.repeat_interleave(n, 0)
        attended, _ = self.attn(self.norm1(tokens), self.norm1(tokens),
                                self.norm1(tokens), key_padding_mask=key_padding,
                                need_weights=False)
        tokens = tokens + attended
        tokens = tokens.masked_fill(key_padding[..., None], 0)
        tokens = tokens + self.ffn(self.norm2(tokens))
        tokens = tokens.masked_fill(key_padding[..., None], 0)
        return tokens.reshape(b, n, length, dim).permute(0, 2, 1, 3)


class ImplicitTemplateSpectralCondition(nn.Module):
    """Learn a template condition from native spectral windows without boxes."""

    def __init__(self, dim=128, hidden=64):
        super().__init__()
        self.score = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden),
                                   nn.GELU(), nn.Linear(hidden, 1))
        self.query_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim),
                                        nn.GELU(), nn.Linear(dim, dim))

    def forward(self, windows, valid, spatial_valid=None):
        if windows.ndim != 4 or valid.shape != windows.shape[:2] or not valid.any(1).all():
            raise ValueError("template spectral window contract invalid")
        masked = windows.masked_fill(~valid[:, :, None, None], 0)
        spatial = masked.float().sum(1) / valid.sum(1).clamp_min(1)[:, None, None]
        logits = self.score(spatial.to(windows.dtype)).squeeze(-1).float()
        if spatial_valid is not None:
            if spatial_valid.shape != logits.shape or not spatial_valid.any(1).all():
                raise ValueError("template spatial validity contract invalid")
            logits = logits.masked_fill(~spatial_valid, torch.finfo(logits.dtype).min)
        weights = logits.softmax(-1)
        pooled = (weights[..., None] * spatial).sum(1)
        return self.query_proj(pooled.to(windows.dtype)), weights


class NativeSpectralEncoderV04(nn.Module):
    """Ordered Conv3D windows, window MHSA, and nonlinear conditional pooling."""

    def __init__(self, c_max=25, dim=128, heads=4, attention_depth=1,
                 num_domains=3, adapter_dim=32, target_aggregation=True,
                 domain_adapter=True):
        super().__init__()
        self.c_max = c_max
        self.dim = dim
        self.num_domains = num_domains
        self.target_aggregation = target_aggregation
        self.patch = nn.Conv3d(1, dim, (3, 16, 16), stride=(1, 16, 16))
        self.norm = nn.LayerNorm(dim)
        self.window_position = nn.Parameter(torch.zeros(c_max - 2, dim))
        nn.init.trunc_normal_(self.window_position, std=.02)
        self.window_blocks = nn.ModuleList(SpectralWindowBlock(dim, heads)
                                           for _ in range(attention_depth))
        self.domain_embed = nn.Embedding(num_domains, dim)
        if target_aggregation:
            self.score_feature = nn.Linear(dim, dim)
            self.score_query = nn.Linear(dim, dim, bias=False)
            self.score_domain = nn.Linear(dim, dim, bias=False)
            self.score_position = nn.Linear(dim, dim, bias=False)
            self.score_out = nn.Linear(dim, 1)
        else:
            # E1 retains the v0.3 linear pooling equation for an isolated
            # spectral-window attention ablation.
            self.window_score = nn.Linear(dim, 1)
        self.adapter_norm = nn.LayerNorm(dim)
        self.adapters = (nn.ModuleList(nn.Sequential(nn.Linear(dim, adapter_dim),
                                                      nn.GELU(), nn.Linear(adapter_dim, dim))
                                       for _ in range(num_domains))
                         if domain_adapter else None)
        self.adapter_scale = nn.Parameter(torch.tensor(.01)) if domain_adapter else None

    def encode_windows(self, image, band_valid):
        if image.ndim != 4 or image.shape[1] != self.c_max:
            raise ValueError("native image must have Cmax ordered bands")
        b, c, h, w = image.shape
        if h % 16 or w % 16 or band_valid.shape != (b, c):
            raise ValueError("native patch/image mask contract mismatch")
        band_valid = band_valid.bool()
        valid = band_valid.unfold(1, 3, 1).all(-1)
        if not valid.any(-1).all():
            raise ValueError("sample has no valid adjacent spectral triplet")
        # An isolated valid band without any valid triplet is not silently lost.
        covered = F.pad(valid, (0, 2)) | F.pad(valid, (1, 1)) | F.pad(valid, (2, 0))
        if (band_valid & ~covered).any():
            raise ValueError("valid band is not covered by a valid 3-band window")
        cleaned = torch.where(band_valid[:, :, None, None], image,
                              torch.zeros_like(image))
        if not torch.isfinite(cleaned).all():
            raise ValueError("nonfinite value in a valid native band")
        windows = self.patch(cleaned[:, None]).permute(0, 2, 3, 4, 1)
        windows = self.norm(windows.reshape(b, c - 2, (h // 16) * (w // 16), self.dim))
        windows = windows.masked_fill(~valid[:, :, None, None], 0)
        for block in self.window_blocks:
            windows = block(windows, valid)
        return windows, valid

    def aggregate_windows(self, windows, valid, query, domain, return_weights=False):
        b = windows.shape[0]
        if query.shape != (b, self.dim) or domain.shape != (b,):
            raise ValueError("native target/domain contract mismatch")
        if domain.dtype != torch.long or (domain < 0).any() or (domain >= self.num_domains).any():
            raise ValueError("unknown spectral domain")
        if self.target_aggregation:
            hidden = (self.score_feature(windows) +
                      self.score_query(query)[:, None, None] +
                      self.score_domain(self.domain_embed(domain))[:, None, None] +
                      self.score_position(self.window_position)[None, :, None])
            logits = self.score_out(F.gelu(hidden)).squeeze(-1)
        else:
            logits = self.window_score(windows).squeeze(-1)
        logits = logits.masked_fill(~valid[:, :, None], torch.finfo(logits.dtype).min)
        weight = logits.float().softmax(1).to(windows.dtype)
        weight = weight.masked_fill(~valid[:, :, None], 0)
        native = (weight[..., None] * windows).sum(1)
        if self.adapters is not None:
            routed = torch.zeros_like(native)
            for domain_id in domain.unique().tolist():
                index = (domain == domain_id).nonzero(as_tuple=True)[0]
                part = self.adapters[domain_id](self.adapter_norm(native.index_select(0, index)))
                routed = routed.index_copy(0, index, part)
            native = native + self.adapter_scale * routed
        if return_weights:
            return native, valid, weight
        return native

    def forward(self, image, band_valid, query, domain, return_weights=False):
        windows, valid = self.encode_windows(image, band_valid)
        return self.aggregate_windows(windows, valid, query, domain, return_weights)


class TCSAV04(LegacyTCSA):
    """Reuse v0.3 smooth-centre groups; replace only its native encoder."""

    def __init__(self, c_max=25, groups=2, dim=128, attention_depth=1,
                 target_aggregation=True, domain_adapter=True, use_sam=True):
        super().__init__(c_max=c_max, groups=groups, query_dim=dim,
                         spectral_dim=dim, use_native=False, use_sam=use_sam,
                         projection_version="smooth_centers")
        self.enhanced_native = NativeSpectralEncoderV04(
            c_max=c_max, dim=dim, attention_depth=attention_depth,
            target_aggregation=target_aggregation, domain_adapter=domain_adapter)

    def encode_template(self, image, box, band_valid, domain):
        state = super().encode_template(image, box, band_valid)
        native = self.enhanced_native(image, band_valid, state.query, domain)
        return SpectralTemplateV04(state.query, state.band_valid, state.group_weights,
                                   state.sam_weights, state.groups, native,
                                   state.sam_image, domain.clone())

    def encode_search(self, image, state, band_valid, domain):
        if not torch.equal(domain, state.domain):
            raise ValueError("template/search domain differs")
        groups, _, sam = super().encode_search(image, state, band_valid)
        native = self.enhanced_native(image, band_valid, state.query, domain)
        return groups, native, sam


class ImplicitTCSAV04(TCSAV04):
    """Box-free template condition; projection weights retain smooth-centre semantics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        del self.query  # Explicit target/background statistic is absent in this topology.
        self.implicit_condition = ImplicitTemplateSpectralCondition(self.enhanced_native.dim)

    def encode_template(self, image, band_valid, domain):
        if image.ndim != 4 or band_valid.shape != image.shape[:2] or image.shape[1] != self.c_max:
            raise ValueError("template/band mask contract mismatch")
        windows, valid = self.enhanced_native.encode_windows(image, band_valid)
        q, _ = self.implicit_condition(windows, valid)
        native = self.enhanced_native.aggregate_windows(windows, valid, q, domain)
        b, c, _, _ = image.shape
        band_valid = band_valid.bool()
        cleaned = torch.where(band_valid[:, :, None, None], image, torch.zeros_like(image))
        counts = band_valid.sum(-1).clamp_min(2)
        position = torch.arange(c, device=image.device, dtype=image.dtype)[None] / (counts - 1)[:, None]
        group_logits = torch.einsum(
            "bkd,cd->bkc", self.group_queries.reshape(1, -1, q.shape[-1]) + q[:, None],
            self.band_embed).reshape(b, self.groups, 3, c) / q.shape[-1] ** .5
        centers = torch.sigmoid(self.group_center_logits[None] +
                                self.center_shift(q).reshape(b, self.groups, 3))
        group_logits = group_logits - .5 * ((position[:, None, None] -
                                             centers[:, :, :, None]) / self.group_width).square()
        group_weights = group_logits.masked_fill(
            ~band_valid[:, None, None], torch.finfo(group_logits.dtype).min).softmax(-1)
        if self.sam_queries is not None:
            sam_logits = torch.einsum("bkd,cd->bkc", self.sam_queries[None] + q[:, None],
                                      self.band_embed) / q.shape[-1] ** .5
            sam_centers = torch.sigmoid(self.sam_center_logits)
            sam_logits = sam_logits - .5 * ((position[:, None] -
                                             sam_centers[None, :, None]) / self.group_width).square()
            sam_weights = sam_logits.masked_fill(
                ~band_valid[:, None], torch.finfo(sam_logits.dtype).min).softmax(-1)
        else:
            sam_weights = None
        groups = torch.einsum("bgkc,bchw->bgkhw", group_weights, cleaned)
        sam_image = (torch.einsum("bkc,bchw->bkhw", sam_weights, cleaned)
                     if sam_weights is not None else None)
        return SpectralTemplateV04(q, band_valid.clone(), group_weights, sam_weights,
                                   groups, native, sam_image, domain.clone())
