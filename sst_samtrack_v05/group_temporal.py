"""Template-conditioned group queries and sparse-frame causal history decoder."""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from sst_samtrack.temporal import SCTM


@dataclass(frozen=True)
class GroupEntry:
    visual: torch.Tensor       # [B,G,P,512]
    spectral: torch.Tensor     # [B,G,P,128]
    frame_id: torch.Tensor     # [B]
    valid: torch.Tensor        # [B]


@dataclass(frozen=True)
class GroupHistory:
    recent: tuple = ()


class GroupQueryEncoder(nn.Module):
    def __init__(self, queries=4, groups=2, spectral_dim=128):
        super().__init__()
        self.groups, self.queries = groups, queries
        self.visual_query = nn.Embedding(queries, 512)
        self.spectral_query = nn.Embedding(queries, spectral_dim)
        self.group_visual = nn.Embedding(groups, 512)
        self.group_spectral = nn.Embedding(groups, spectral_dim)
        self.template_visual = nn.Linear(spectral_dim, 512)
        self.template_spectral = nn.Linear(spectral_dim, spectral_dim)
        self.qv = nn.Linear(512, 256)
        self.kv = nn.Linear(512, 256)
        self.vv = nn.Linear(512, 512)
        self.qs = nn.Linear(spectral_dim, 64)
        self.ks = nn.Linear(spectral_dim, 64)
        self.vs = nn.Linear(spectral_dim, spectral_dim)
        self.beta_raw = nn.Parameter(torch.tensor(-2.97))

    def forward(self, groups, spectral, template_condition):
        b, t, g, n, d = groups.shape
        if (g != self.groups or d != 512 or spectral.shape != (b, t, n, 128) or
                template_condition.shape != (b, 128)):
            raise ValueError('group query contract mismatch')
        qv = (self.visual_query.weight[None, None, None] +
              self.group_visual.weight[None, None, :, None] +
              self.template_visual(template_condition)[:, None, None, None])
        qs = (self.spectral_query.weight[None, None, None] +
              self.group_spectral.weight[None, None, :, None] +
              self.template_spectral(template_condition)[:, None, None, None])
        with torch.autocast(device_type=groups.device.type, enabled=False):
            visual_logits = self.qv(qv.float()) @ self.kv(groups.float()).transpose(-1, -2)
            visual_logits = visual_logits / math.sqrt(256)
            qs_n = F.normalize(self.qs(qs.float()), dim=-1, eps=1e-6)
            ks_n = F.normalize(self.ks(spectral.float()), dim=-1, eps=1e-6)
            logits = visual_logits + F.softplus(self.beta_raw.float()) * (
                qs_n @ ks_n[:, :, None].transpose(-1, -2))
            attention = logits.softmax(-1)
        tokens_v = attention.to(groups.dtype) @ self.vv(groups)
        values_s = self.vs(spectral)[:, :, None].expand(b, t, g, n, 128)
        tokens_s = attention.to(values_s.dtype) @ values_s
        return tokens_v, tokens_s, attention


class TemplateGroupGate(nn.Module):
    """Late template/spectrum conditioned spatial adjustment before query extraction."""
    def __init__(self):
        super().__init__()
        self.visual = nn.LayerNorm(512)
        self.spectral = nn.LayerNorm(128)
        self.condition = nn.Linear(128, 128)
        self.group = nn.Embedding(2, 128)
        self.gate = nn.Sequential(nn.Linear(512 + 128 + 128, 128), nn.GELU(),
                                  nn.Linear(128, 512), nn.Sigmoid())
        self.delta = nn.Linear(128, 512)
        self.eta = nn.Parameter(torch.tensor(.01))

    def forward(self, groups, spectral, condition):
        b, t, g, n, _ = groups.shape
        if g != 2 or spectral.shape != (b, t, n, 128):
            raise ValueError('template group gate contract mismatch')
        contextual = (self.condition(condition)[:, None, None, None] +
                      self.group.weight[None, None, :, None]).expand(b, t, g, n, 128)
        spec = self.spectral(spectral)[:, :, None].expand(b, t, g, n, 128)
        gate = self.gate(torch.cat((self.visual(groups), spec, contextual), -1))
        return groups + self.eta * gate * self.delta(spec)


class GroupTemporalDecoder(nn.Module):
    def __init__(self, queries=4, history=3, context_drop=.1):
        super().__init__()
        self.encoder = GroupQueryEncoder(queries=queries)
        self.attention = SCTM(dim=512, spectral_dim=128, heads=8,
                              spectral_bias=True, time_bias=False)
        self.attention.time_bias.requires_grad_(False)
        self.history, self.context_drop = history, context_drop

    def _decode(self, visual, spectral, memory_v, memory_s, allowed):
        rows = allowed.any(-1).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return visual
        updated = self.attention._attend(visual.index_select(0, rows),
                                          spectral.index_select(0, rows),
                                          memory_v.index_select(0, rows),
                                          memory_s.index_select(0, rows),
                                          allowed.index_select(0, rows))
        return visual.index_copy(0, rows, updated)

    def joint(self, groups, spectral, condition, frame_ids, search_valid=None):
        b, t, g, n, d = groups.shape
        if n != 256 or d != 512 or g != 2 or frame_ids is None or frame_ids.shape != (b, t):
            raise ValueError('group temporal requires real [B,T] frame IDs and 16x16 grid')
        if search_valid is None:
            search_valid = torch.ones_like(frame_ids, dtype=torch.bool)
        if search_valid.shape != (b, t):
            raise ValueError('search valid mask mismatch')
        token_v, token_s, attention = self.encoder(groups, spectral, condition)
        if self.history == 0 or t == 1:
            return groups, (token_v, token_s), attention
        idx = torch.arange(t, device=groups.device)
        allowed = ((idx[:, None] > idx[None, :]) &
                   (idx[:, None] - idx[None, :] <= self.history))[None].expand(b, -1, -1)
        allowed = allowed & (frame_ids[:, :, None] > frame_ids[:, None, :])
        allowed = allowed & search_valid[:, :, None] & search_valid[:, None, :]
        if self.training and self.context_drop:
            allowed = allowed & (torch.rand(b, t, device=groups.device) >= self.context_drop)[:, None, :]
        p = token_v.shape[-2]
        memory_v = token_v[:, None].expand(b, t, t, g, p, d)
        memory_v = memory_v.permute(0, 1, 3, 2, 4, 5).reshape(b * t * g, t * p, d)
        memory_s = token_s[:, None].expand(b, t, t, g, p, 128)
        memory_s = memory_s.permute(0, 1, 3, 2, 4, 5).reshape(b * t * g, t * p, 128)
        mask = allowed[:, :, None].expand(b, t, g, t).reshape(b * t * g, t)
        mask = mask.repeat_interleave(p, -1)
        visual = groups.reshape(b * t * g, n, d).transpose(1, 2).reshape(b * t * g, d, 16, 16)
        spec = spectral[:, :, None].expand(b, t, g, n, 128)
        spec = spec.reshape(b * t * g, n, 128).transpose(1, 2).reshape(b * t * g, 128, 16, 16)
        result = self._decode(visual, spec, memory_v, memory_s, mask)
        return result.flatten(2).transpose(1, 2).reshape(b, t, g, n, d), (token_v, token_s), attention

    def online(self, groups, spectral, condition, history, frame_id):
        b, g, n, d = groups.shape
        if g != 2 or n != 256 or frame_id.shape != (b,):
            raise ValueError('group online contract mismatch')
        token_v, token_s, attention = self.encoder(groups[:, None], spectral[:, None], condition)
        current = groups.reshape(b * g, n, d).transpose(1, 2).reshape(b * g, d, 16, 16)
        if not history.recent or self.history == 0:
            return groups, (token_v[:, 0], token_s[:, 0]), attention
        entries = history.recent[-self.history:]
        p = token_v.shape[-2]
        mem_v = torch.stack([e.visual for e in entries], 2).reshape(b * g, len(entries) * p, d)
        mem_s = torch.stack([e.spectral for e in entries], 2).reshape(b * g, len(entries) * p, 128)
        allowed = torch.stack([e.valid & (e.frame_id < frame_id) for e in entries], 1)
        allowed = allowed[:, None].expand(b, g, len(entries)).reshape(b * g, len(entries))
        allowed = allowed.repeat_interleave(p, -1)
        spec = spectral[:, None].expand(b, g, n, 128).reshape(b * g, n, 128)
        spec = spec.transpose(1, 2).reshape(b * g, 128, 16, 16)
        result = self._decode(current, spec, mem_v, mem_s, allowed)
        return result.flatten(2).transpose(1, 2).reshape(b, g, n, d), (token_v[:, 0], token_s[:, 0]), attention

    def append(self, history, tokens, frame_id, valid=None):
        visual, spectral = tokens
        b = visual.shape[0]
        if valid is None:
            valid = torch.ones(b, dtype=torch.bool, device=visual.device)
        entry = GroupEntry(visual.detach(), spectral.detach(), frame_id.long().detach(), valid.bool().detach())
        return GroupHistory((history.recent + (entry,))[-self.history:] if self.history else ())
