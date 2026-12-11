from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class SpectralState:
    query: torch.Tensor
    template_weights: torch.Tensor


@dataclass
class SpectralOutput:
    projected: torch.Tensor
    pyramid: tuple
    weights: torch.Tensor


class TCSA(nn.Module):
    def __init__(self, c_max=25, dim=128, domains=16, condition=True, native=True):
        super().__init__()
        self.c_max, self.dim = c_max, dim
        self.condition, self.native = condition, native
        self.stem = nn.Sequential(nn.Conv2d(1, dim // 2, 4, 4), nn.GELU(), nn.Conv2d(dim // 2, dim, 3, padding=1), nn.GELU())
        self.band_embed = nn.Embedding(c_max, dim)
        self.domain_embed = nn.Embedding(domains, dim)
        self.wave_embed = nn.Linear(1, dim)
        self.query = nn.Sequential(nn.Linear(dim * 3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.search_key = nn.Linear(dim, dim)
        self.rgb_keys = nn.Parameter(torch.randn(3, dim) * .02)
        self.rgb_bias = nn.Parameter(torch.randn(3, c_max) * .001)
        self.native_proj = nn.Conv2d(dim, dim, 1)
        self.down = nn.ModuleList([nn.Sequential(nn.Conv2d(dim, dim, 3, 2, 1), nn.GELU()) for _ in range(3)])

    def _check(self, x, valid, domain, wavelengths):
        if x.ndim != 4 or x.shape[1] != self.c_max or valid.shape != x.shape[:2]:
            raise ValueError("HSI [B,Cmax,H,W] and band_mask [B,Cmax] required")
        if not valid.dtype == torch.bool or not valid.any(-1).all():
            raise ValueError("each sample needs at least one valid band")
        if domain.shape != (x.shape[0],):
            raise ValueError("domain must be [B]")
        if wavelengths is not None and wavelengths.shape != valid.shape:
            raise ValueError("wavelengths must be [B,Cmax]")

    def _bands(self, x, valid, domain, wavelengths):
        self._check(x, valid, domain, wavelengths)
        b, c, h, w = x.shape
        e = self.stem((x * valid[:, :, None, None]).reshape(b * c, 1, h, w))
        e = e.reshape(b, c, self.dim, *e.shape[-2:])
        ids = torch.arange(c, device=x.device)
        meta = self.band_embed(ids)[None] + self.domain_embed(domain)[:, None]
        if wavelengths is not None:
            meta = meta + self.wave_embed(wavelengths[:, :, None]) * valid[:, :, None]
        return e + meta[..., None, None]

    def encode_template(self, x, box, valid, domain, wavelengths=None):
        e = self._bands(x, valid, domain, wavelengths)
        b, c, d, h, w = e.shape
        yy, xx = torch.meshgrid((torch.arange(h, device=x.device) + .5) / h,
                                (torch.arange(w, device=x.device) + .5) / w, indexing="ij")
        sharp = float(2 * min(h, w))
        def soft_rectangle(lower, upper):
            return (torch.sigmoid((xx[None] - lower[:, 0, None, None]) * sharp) *
                    torch.sigmoid((upper[:, 0, None, None] - xx[None]) * sharp) *
                    torch.sigmoid((yy[None] - lower[:, 1, None, None]) * sharp) *
                    torch.sigmoid((upper[:, 1, None, None] - yy[None]) * sharp))
        inside = soft_rectangle(box[:, :2], box[:, 2:])
        # A soft local ring remains defined even for almost full-frame boxes.
        center = (box[:, :2] + box[:, 2:]) / 2
        half = (box[:, 2:] - box[:, :2]).clamp_min(1e-3) * .75
        outer = soft_rectangle(center - half, center + half)
        bg = (outer - inside).clamp_min(0)
        bg = torch.where(bg.sum((-1, -2))[:, None, None] > 1e-4, bg, 1 - inside)
        obj = (e * inside[:, None, None]).sum((-1, -2)) / inside.sum((-1, -2)).clamp_min(1e-6)[:, None, None]
        back = (e * bg[:, None, None]).sum((-1, -2)) / bg.sum((-1, -2)).clamp_min(1e-6)[:, None, None]
        q = self.query(torch.cat((obj, back, obj - back), -1)) * valid[..., None]
        return SpectralState(q, self._weights(q, q, valid))

    def _weights(self, q, e, valid):
        score = (self.search_key(e) * q).sum(-1) / self.dim ** .5
        if not self.condition:
            score = self.search_key(e).mean(-1)
        return score.masked_fill(~valid, torch.finfo(score.dtype).min).softmax(-1)

    def forward_search(self, x, state, valid, domain, wavelengths=None):
        e = self._bands(x, valid, domain, wavelengths)
        desc = e.mean((-1, -2))
        q = state.query if self.condition else torch.zeros_like(desc)
        weights = self._weights(q, desc, valid)
        rgb_logits = torch.einsum("bcd,kd->bkc", desc + q[:, :, :], self.rgb_keys) / self.dim ** .5
        rgb_logits = rgb_logits + self.rgb_bias[None]
        rgb_logits = rgb_logits + weights.clamp_min(1e-12).log()[:, None]
        rgb_weights = rgb_logits.masked_fill(~valid[:, None], torch.finfo(rgb_logits.dtype).min).softmax(-1)
        projected = torch.einsum("bkc,bchw->bkhw", rgb_weights, x * valid[:, :, None, None])
        native = torch.einsum("bc,bcdhw->bdhw", weights, e)
        if not self.native:
            native = native * 0
        cur = self.native_proj(native)
        pyramid = [cur]
        for down in self.down:
            cur = down(cur)
            pyramid.append(cur)
        return SpectralOutput(projected, tuple(pyramid), rgb_weights)
