"""GT-free implicit query tokens and shared joint/online temporal attention."""
from __future__ import annotations

import torch
from torch import nn

from sst_samtrack.geometry import roi_grid_pool
from sst_samtrack.temporal import SCTM, MemoryEntry, HistoryState


class QueryEncoder(nn.Module):
    def __init__(self, track_dim=512, spectral_dim=128, query_dim=128, inner=256):
        super().__init__()
        self.anchor_query = nn.Linear(query_dim, track_dim)
        self.learned = nn.Parameter(torch.randn(4, track_dim) * .02)
        self.q = nn.Linear(track_dim, inner)
        self.k = nn.Linear(track_dim, inner)
        self.v = nn.Linear(track_dim, track_dim)
        self.vs = nn.Linear(spectral_dim, spectral_dim)

    def anchor(self, independent_template, native_template, box, query):
        # Independent template stem has never attended to a Search. The only
        # GT use is this first-frame target box.
        b, n, d = independent_template.shape
        side = int(n ** .5)
        if side * side != n:
            raise ValueError("template stem is not a square token grid")
        visual_map = independent_template.transpose(1,2).reshape(b,d,side,side)
        spectral_map = native_template.transpose(1,2).reshape(b,native_template.shape[-1],side,side)
        visual = roi_grid_pool(visual_map, box, 2)
        spectral = roi_grid_pool(spectral_map, box, 2)
        visual = visual + self.anchor_query(query)[:,None] + self.learned[None]
        return visual, spectral

    def forward(self, dense, spectral, anchor):
        # dense [B,T,N,512], spectral [B,T,N,Ds]. The same attention weights
        # gather visual and native spectral values from each Search.
        q = self.q(anchor)[:,None]
        attention = ((q @ self.k(dense).transpose(-1,-2)) /
                     self.q.out_features ** .5).softmax(-1)
        return attention @ self.v(dense), attention @ self.vs(spectral)


class QueryTemporal(nn.Module):
    def __init__(self, spectral_dim=128, context_drop=.1, history=4):
        super().__init__()
        self.encoder = QueryEncoder(spectral_dim=spectral_dim)
        self.attention = SCTM(dim=512, spectral_dim=spectral_dim, heads=8,
                              spectral_bias=True, time_bias=False)
        # The inherited SCTM allocates a time-bias embedding even when its
        # optional frame-id bias is disabled. Exclude that unused table.
        self.attention.time_bias.requires_grad_(False)
        self.context_drop = context_drop
        self.history = history

    def make_anchor(self, template_stem, template_native, box, query):
        visual, spectral = self.encoder.anchor(template_stem, template_native, box, query)
        b = visual.shape[0]
        return MemoryEntry(visual, spectral,
                           box.detach(), torch.full((b,), -1, device=box.device, dtype=torch.long),
                           torch.ones(b, device=box.device, dtype=torch.bool))

    def joint(self, dense, spectral, anchor, frame_ids=None):
        b,t,n,d = dense.shape
        side = int(n ** .5)
        if side * side != n:
            raise ValueError("Search tokens are not a square grid")
        token, token_spec = self.encoder(dense, spectral, anchor.visual)
        visual_map = dense.transpose(-1,-2).reshape(b,t,d,side,side)
        spectral_map = spectral.transpose(-1,-2).reshape(b,t,spectral.shape[-1],side,side)
        output = self.attention.forward_joint(visual_map, spectral_map, anchor,
                                              token, token_spec, frame_ids=frame_ids,
                                              mode="joint_bidirectional",
                                              context_drop=self.context_drop)
        return output.flatten(3).transpose(-1,-2), (token,token_spec)

    def online(self, dense, spectral, history, frame_id):
        b,n,d = dense.shape
        side = int(n ** .5)
        visual_map = dense.transpose(1,2).reshape(b,d,side,side)
        spectral_map = spectral.transpose(1,2).reshape(b,spectral.shape[-1],side,side)
        output = self.attention(visual_map, spectral_map, history, frame_id)
        token, token_spec = self.encoder(dense[:,None], spectral[:,None], history.anchor.visual)
        return output, (token[:,0],token_spec[:,0])

    def append(self, history, token, token_spec, frame_id):
        b = token.shape[0]
        entry = MemoryEntry(token, token_spec,
                            torch.zeros(b,4,device=token.device,dtype=token.dtype),
                            frame_id.long(), torch.ones(b,device=token.device,dtype=torch.bool))
        return history.append(entry,self.history).detach()


__all__ = ["QueryTemporal", "HistoryState"]
