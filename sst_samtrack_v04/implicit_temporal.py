"""Box-free spectral query extraction and slot-prefix temporal interaction."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from sst_samtrack.temporal import SCTM


@dataclass(frozen=True)
class TemporalTokenEntry:
    visual: torch.Tensor
    spectral: torch.Tensor
    frame_id: torch.Tensor
    valid: torch.Tensor

    def detach(self):
        return TemporalTokenEntry(self.visual.detach(), self.spectral.detach(),
                                  self.frame_id.detach(), self.valid.detach())


@dataclass(frozen=True)
class TemporalHistory:
    recent: tuple = ()

    def append(self, entry, capacity):
        return TemporalHistory((self.recent + (entry,))[-capacity:] if capacity else ())

    def detach(self):
        return TemporalHistory(tuple(entry.detach() for entry in self.recent))


class SpectralEnhancedQueryEncoder(nn.Module):
    def __init__(self, num_queries=4, track_dim=512, spectral_dim=128,
                 visual_inner=256, spectral_inner=64, spectral_query=True,
                 beta_init=.05):
        super().__init__()
        if num_queries < 1 or visual_inner < 1 or spectral_inner < 1:
            raise ValueError("query sizes must be positive")
        self.num_queries = num_queries
        self.track_dim = track_dim
        self.spectral_dim = spectral_dim
        self.visual_inner = visual_inner
        self.spectral_query_enabled = spectral_query
        self.visual_query = nn.Embedding(num_queries, track_dim)
        nn.init.normal_(self.visual_query.weight, std=.02)
        self.q = nn.Linear(track_dim, visual_inner)
        self.k = nn.Linear(track_dim, visual_inner)
        self.v = nn.Linear(track_dim, track_dim)
        self.vs = nn.Linear(spectral_dim, spectral_dim)
        if spectral_query:
            self.spectral_query = nn.Embedding(num_queries, spectral_dim)
            nn.init.normal_(self.spectral_query.weight, std=.02)
            self.q_spec = nn.Linear(spectral_dim, spectral_inner)
            self.k_spec = nn.Linear(spectral_dim, spectral_inner)
            self.beta_raw = nn.Parameter(torch.tensor(math.log(math.expm1(beta_init))))

    @property
    def beta(self):
        return F.softplus(self.beta_raw) if self.spectral_query_enabled else None

    def forward(self, dense, spectral, return_attention=False):
        if (dense.ndim != 4 or spectral.ndim != 4 or
                dense.shape[:3] != spectral.shape[:3] or
                dense.shape[-1] != self.track_dim or spectral.shape[-1] != self.spectral_dim):
            raise ValueError("query visual/spectral layout mismatch")
        with torch.autocast(device_type=dense.device.type, enabled=False):
            qv = self.q(self.visual_query.weight).float()[None, None]
            kv = self.k(dense.float())
            logits = (qv @ kv.transpose(-1, -2)) / math.sqrt(self.visual_inner)
            if self.spectral_query_enabled:
                qs = F.normalize(self.q_spec(self.spectral_query.weight).float(), dim=-1,
                                 eps=1e-6)[None, None]
                ks = F.normalize(self.k_spec(spectral.float()), dim=-1, eps=1e-6)
                logits = logits + self.beta.float() * (qs @ ks.transpose(-1, -2))
            attention = logits.softmax(-1)
        values_v = self.v(dense)
        values_s = self.vs(spectral)
        token_v = attention.to(values_v.dtype) @ values_v
        token_s = attention.to(values_s.dtype) @ values_s
        return (token_v, token_s, attention) if return_attention else (token_v, token_s)


class ImplicitQueryTemporal(nn.Module):
    """Parallel prefix training and FIFO online inference share SCTM weights."""

    def __init__(self, spectral_dim=128, context_drop=.1, history=3,
                 num_queries=4, spectral_query=True):
        super().__init__()
        if history < 0 or not 0 <= context_drop < 1:
            raise ValueError("invalid history capacity or context dropout")
        self.encoder = SpectralEnhancedQueryEncoder(num_queries=num_queries,
                                                    spectral_dim=spectral_dim,
                                                    spectral_query=spectral_query)
        self.attention = SCTM(dim=512, spectral_dim=spectral_dim, heads=8,
                              spectral_bias=True, time_bias=False)
        self.attention.time_bias.requires_grad_(False)
        self.context_drop = context_drop
        self.history = history

    def _attend_valid(self, visual, spectral, memory_v, memory_s, allowed):
        """Never call softmax on a row with no valid history."""
        rows = allowed.any(-1).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return visual
        updated = self.attention._attend(visual.index_select(0, rows),
                                         spectral.index_select(0, rows),
                                         memory_v.index_select(0, rows),
                                         memory_s.index_select(0, rows),
                                         allowed.index_select(0, rows))
        return visual.index_copy(0, rows, updated)

    def joint(self, dense, spectral, frame_ids=None, search_valid=None):
        if dense.ndim != 4 or spectral.shape[:3] != dense.shape[:3]:
            raise ValueError("joint visual/spectral layout mismatch")
        b, t, n, d = dense.shape
        side = math.isqrt(n)
        if side * side != n or d != 512 or spectral.shape[-1] != self.encoder.spectral_dim:
            raise ValueError("joint Search grid mismatch")
        if frame_ids is not None and frame_ids.shape != (b, t):
            raise ValueError("frame IDs must be [B,T]")
        if search_valid is None:
            search_valid = torch.ones(b, t, dtype=torch.bool, device=dense.device)
        if search_valid.shape != (b, t):
            raise ValueError("search validity must be [B,T]")
        token_v, token_s = self.encoder(dense, spectral)
        visual = dense.transpose(-1, -2).reshape(b * t, d, side, side)
        if t == 1 or self.history == 0:
            return visual.reshape(b, t, d, side, side).flatten(3).transpose(-1, -2), (token_v, token_s)
        slots = torch.arange(t, device=dense.device)
        distance = slots[:, None] - slots[None, :]
        allowed_slots = ((distance > 0) & (distance <= self.history))[None].expand(b, -1, -1).clone()
        allowed_slots &= search_valid[:, None, :] & search_valid[:, :, None]
        if frame_ids is not None:
            allowed_slots &= frame_ids[:, :, None] != frame_ids[:, None, :]
        if self.training and self.context_drop:
            allowed_slots &= (torch.rand(b, t, device=dense.device) >= self.context_drop)[:, None, :]
        p = token_v.shape[2]
        allowed = allowed_slots.repeat_interleave(p, -1).reshape(b * t, t * p)
        memory_v = token_v[:, None].expand(b, t, t, p, d).reshape(b * t, t * p, d)
        ds = spectral.shape[-1]
        memory_s = token_s[:, None].expand(b, t, t, p, ds).reshape(b * t, t * p, ds)
        spectral_map = spectral.transpose(-1, -2).reshape(b * t, ds, side, side)
        result = self._attend_valid(visual, spectral_map, memory_v, memory_s, allowed)
        return result.flatten(2).transpose(-1, -2).reshape(b, t, n, d), (token_v, token_s)

    def online(self, dense, spectral, history, frame_id):
        if dense.ndim != 3 or spectral.shape[:2] != dense.shape[:2]:
            raise ValueError("online visual/spectral layout mismatch")
        b, n, d = dense.shape
        side = math.isqrt(n)
        if side * side != n or d != 512 or spectral.shape[-1] != self.encoder.spectral_dim:
            raise ValueError("online Search grid mismatch")
        token_v, token_s = self.encoder(dense[:, None], spectral[:, None])
        visual = dense.transpose(1, 2).reshape(b, d, side, side)
        if not history.recent or self.history == 0:
            return visual, (token_v[:, 0], token_s[:, 0])
        entries = history.recent[-self.history:]
        p = token_v.shape[2]
        memory_v = torch.cat([entry.visual for entry in entries], 1)
        memory_s = torch.cat([entry.spectral for entry in entries], 1)
        allowed = torch.stack([entry.valid & (entry.frame_id < frame_id)
                               for entry in entries], 1).repeat_interleave(p, 1)
        spectral_map = spectral.transpose(1, 2).reshape(b, spectral.shape[-1], side, side)
        result = self._attend_valid(visual, spectral_map, memory_v, memory_s, allowed)
        return result, (token_v[:, 0], token_s[:, 0])

    def append(self, history, token, token_spec, frame_id, valid=None):
        b = token.shape[0]
        if valid is None:
            valid = torch.ones(b, device=token.device, dtype=torch.bool)
        entry = TemporalTokenEntry(token, token_spec, frame_id.long(), valid.bool())
        return history.append(entry, self.history).detach()
