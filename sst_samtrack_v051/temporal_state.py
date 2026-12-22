"""Causal, differentiable group-state recurrence for the v0.5.1 E1 experiments.

The legacy v0.5 GroupTemporalDecoder remains untouched.  Both joint training
and online inference call ``step`` and store its *updated* visual/spectral state.
"""
from __future__ import annotations

import torch
from torch import nn

from dataclasses import dataclass

from sst_samtrack_v05.group_temporal import GroupHistory, GroupQueryEncoder
from sst_samtrack.temporal import SCTM


@dataclass(frozen=True)
class RecurrentEntry:
    visual: torch.Tensor
    spectral: torch.Tensor
    frame_id: torch.Tensor
    valid: torch.Tensor
    band_ids: torch.Tensor | None = None


class RecurrentGroupTemporalDecoder(nn.Module):
    """Update G×Q target tokens using template, observation and valid past state."""

    def __init__(self, groups=2, queries=4, history=3, context_drop=.1,
                 cross_group=False, relative_slot=False, dim=256,
                 band_identity=False):
        super().__init__()
        if groups < 1 or queries < 1 or history < 1 or dim % 8:
            raise ValueError('invalid recurrent group/query/history/dimension contract')
        self.groups, self.queries, self.history = groups, queries, history
        self.context_drop = context_drop
        self.cross_group = cross_group
        self.relative_slot = relative_slot
        self.band_identity = band_identity
        self.encoder = GroupQueryEncoder(queries, groups)
        self.observation = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, dim))
        self.template = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, dim))
        self.template_attn = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.history_attn = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.self_attn = (nn.MultiheadAttention(dim, 8, batch_first=True)
                          if cross_group else None)
        self.norm_template = nn.LayerNorm(dim)
        self.norm_history = nn.LayerNorm(dim)
        self.norm_self = nn.LayerNorm(dim) if cross_group else None
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                 nn.Linear(4 * dim, dim))
        self.visual_out = nn.Linear(dim, 512)
        self.spectral_out = nn.Linear(dim, 128)
        self.template_scale = nn.Parameter(torch.tensor(.01))
        self.history_scale = nn.Parameter(torch.tensor(.01))
        self.self_scale = nn.Parameter(torch.tensor(.01)) if cross_group else None
        self.update_scale = nn.Parameter(torch.tensor(.01))
        self.slot_embedding = nn.Embedding(history, dim) if relative_slot else None
        self.band_embedding = nn.Embedding(25, 64) if band_identity else None
        self.band_order = nn.Linear(3 * 64, dim) if band_identity else None
        self.dense_attention = SCTM(dim=512, spectral_dim=128, heads=8,
                                    spectral_bias=True, time_bias=False)
        self.dense_attention.time_bias.requires_grad_(False)

    def _band_content(self, band_ids):
        if self.band_embedding is None:
            return None
        if (band_ids is None or band_ids.shape[-2:] != (self.groups, 3) or
                (band_ids < 0).any() or (band_ids >= 25).any()):
            raise ValueError('ordered dynamic band IDs required')
        embedded = self.band_embedding(band_ids).flatten(-2)
        return self.band_order(embedded)[:, :, None]

    def _history_update(self, hidden, history, frame_id):
        """Attend only to strictly older, valid, updated states; skip empty rows."""
        entries = history.recent[-self.history:]
        if not entries:
            return hidden
        b, g, q, d = hidden.shape
        pieces = []
        validity = []
        for age, entry in enumerate(reversed(entries)):
            if entry.visual.shape != (b, g, q, 512) or entry.spectral.shape != (b, g, q, 128):
                raise ValueError('stored recurrent state shape differs from current state')
            token = self.observation(torch.cat((entry.visual, entry.spectral), -1))
            if self.band_identity:
                token = token + self._band_content(entry.band_ids)
            if self.slot_embedding is not None:
                token = token + self.slot_embedding.weight[age]
            pieces.append(token)
            validity.append(entry.valid & (entry.frame_id < frame_id))
        memory = torch.stack(pieces, 1)  # [B,H,G,Q,D]
        allowed = torch.stack(validity, 1)  # [B,H]
        if self.training and self.context_drop:
            allowed = allowed & (torch.rand_like(allowed.float()) >= self.context_drop)
        if self.cross_group:
            query = hidden.reshape(b, g * q, d)
            keys = memory.reshape(b, len(entries) * g * q, d)
            mask = allowed.repeat_interleave(g * q, 1)
        else:
            query = hidden.reshape(b * g, q, d)
            keys = memory.permute(0, 2, 1, 3, 4).reshape(b * g, len(entries) * q, d)
            mask = allowed[:, None].expand(b, g, len(entries)).reshape(b * g, len(entries))
            mask = mask.repeat_interleave(q, 1)
        rows = mask.any(-1).nonzero(as_tuple=True)[0]
        if rows.numel():
            selected = self.norm_history(query.index_select(0, rows))
            attended, _ = self.history_attn(selected, keys.index_select(0, rows),
                                             keys.index_select(0, rows),
                                             key_padding_mask=~mask.index_select(0, rows),
                                             need_weights=False)
            query = query.index_copy(0, rows,
                                     query.index_select(0, rows) + self.history_scale * attended)
        return query.reshape(b, g, q, d)

    def step(self, groups, spectral, condition, template_spectral, history, frame_id,
             band_ids=None):
        """One causal step: [B,G,256,512] → dense and updated [B,G,Q,*] state."""
        b, g, n, d = groups.shape
        if (g != self.groups or n != 256 or d != 512 or
                spectral.shape != (b, 256, 128) or condition.shape != (b, 128) or
                template_spectral.shape != (b, 64, 128) or frame_id.shape != (b,)):
            raise ValueError('recurrent temporal input contract mismatch')
        observed_v, observed_s, attention = self.encoder(
            groups[:, None], spectral[:, None], condition)
        observed_v, observed_s = observed_v[:, 0], observed_s[:, 0]
        hidden = self.observation(torch.cat((observed_v, observed_s), -1))
        if self.band_identity:
            if band_ids is None or band_ids.shape != (b, g, 3):
                raise ValueError('current dynamic group band IDs differ')
            hidden = hidden + self._band_content(band_ids)
        template = self.template(template_spectral)
        query = self.norm_template(hidden.reshape(b, g * self.queries, -1))
        identity, _ = self.template_attn(query, template, template, need_weights=False)
        hidden = hidden + self.template_scale * identity.reshape_as(hidden)
        hidden = self._history_update(hidden, history, frame_id)
        if self.self_attn is not None:
            query = self.norm_self(hidden.reshape(b, g * self.queries, -1))
            related, _ = self.self_attn(query, query, query, need_weights=False)
            hidden = hidden + self.self_scale * related.reshape_as(hidden)
        hidden = hidden + self.update_scale * self.ffn(self.norm_ffn(hidden))
        state_v = observed_v + self.update_scale * self.visual_out(hidden)
        state_s = observed_s + self.update_scale * self.spectral_out(hidden)
        visual_grid = groups.reshape(b * g, n, 512).transpose(1, 2).reshape(b * g, 512, 16, 16)
        spectral_grid = spectral[:, None].expand(b, g, n, 128)
        spectral_grid = spectral_grid.reshape(b * g, n, 128).transpose(1, 2).reshape(b * g, 128, 16, 16)
        dense = self.dense_attention._attend(
            visual_grid, spectral_grid, state_v.reshape(b * g, self.queries, 512),
            state_s.reshape(b * g, self.queries, 128),
            torch.ones(b * g, self.queries, device=groups.device, dtype=torch.bool))
        dense = dense.flatten(2).transpose(1, 2).reshape(b, g, n, 512)
        state = (state_v, state_s, band_ids) if self.band_identity else (state_v, state_s)
        return dense, state, attention

    def append(self, history, state, frame_id, valid=None, detach=False):
        """Keep the last H post-update states; detach only for online caching."""
        visual, spectral = state[:2]
        band_ids = state[2] if len(state) == 3 else None
        b = visual.shape[0]
        if valid is None:
            valid = torch.ones(b, device=visual.device, dtype=torch.bool)
        if visual.shape != (b, self.groups, self.queries, 512) or spectral.shape != (
                b, self.groups, self.queries, 128):
            raise ValueError('recurrent append state shape mismatch')
        if frame_id.shape != (b,) or valid.shape != (b,):
            raise ValueError('recurrent append metadata shape mismatch')
        if self.band_identity and (band_ids is None or
                                   band_ids.shape != (b, self.groups, 3)):
            raise ValueError('dynamic state must preserve ordered band IDs')
        entry = RecurrentEntry(visual.detach() if detach else visual,
                               spectral.detach() if detach else spectral,
                               frame_id.long().detach(), valid.bool().detach(),
                               band_ids.detach() if band_ids is not None else None)
        return GroupHistory((history.recent + (entry,))[-self.history:])

    def joint(self, groups, spectral, condition, template_spectral, frame_ids,
              search_valid=None, band_ids=None):
        """Apply the same single-step equation in ordered sparse Search slots."""
        b, t, g, n, d = groups.shape
        if (t < 1 or g != self.groups or n != 256 or d != 512 or
                spectral.shape != (b, t, n, 128) or
                template_spectral.shape != (b, t, 64, 128) or frame_ids.shape != (b, t)):
            raise ValueError('recurrent joint contract mismatch')
        if search_valid is None:
            search_valid = torch.ones((b, t), device=groups.device, dtype=torch.bool)
        if search_valid.shape != (b, t):
            raise ValueError('recurrent valid-slot contract mismatch')
        if self.band_identity and (band_ids is None or
                                   band_ids.shape != (b, t, g, 3)):
            raise ValueError('dynamic joint ordered band IDs required')
        history = GroupHistory()
        dense_all, state_v_all, state_s_all, attention_all = [], [], [], []
        for slot in range(t):
            dense, state, attention = self.step(
                groups[:, slot], spectral[:, slot], condition,
                template_spectral[:, slot], history, frame_ids[:, slot],
                band_ids=band_ids[:, slot] if band_ids is not None else None)
            dense_all.append(dense)
            state_v_all.append(state[0])
            state_s_all.append(state[1])
            attention_all.append(attention[:, 0])
            history = self.append(history, state, frame_ids[:, slot],
                                  search_valid[:, slot], detach=False)
        return (torch.stack(dense_all, 1),
                (torch.stack(state_v_all, 1), torch.stack(state_s_all, 1)),
                torch.stack(attention_all, 1))

    def online(self, groups, spectral, condition, template_spectral, history, frame_id,
               band_ids=None):
        return self.step(groups, spectral, condition, template_spectral, history,
                         frame_id, band_ids=band_ids)
