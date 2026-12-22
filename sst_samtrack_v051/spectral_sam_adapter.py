"""E4 explicit native-spectral value injection into frozen SAM2 FPN tokens."""
import torch
from torch import nn


class SpectralContentSAMAdapter(nn.Module):
    """Align same-grid spectral/SAM tokens; optional reverse content exchange."""

    def __init__(self, spectral_dim=128, sam_dim=256, inner_dim=128,
                 heads=4, bidirectional=False):
        super().__init__()
        if inner_dim % heads or min(spectral_dim, sam_dim, inner_dim) <= 0:
            raise ValueError('invalid SAM spectral attention dimensions')
        self.bidirectional = bidirectional
        self.spectral_norm = nn.LayerNorm(spectral_dim)
        self.sam_norm = nn.LayerNorm(sam_dim)
        self.sam_q = nn.Linear(sam_dim, inner_dim)
        self.spectral_kv = nn.Linear(spectral_dim, inner_dim)
        self.into_sam = nn.MultiheadAttention(inner_dim, heads, batch_first=True)
        self.sam_out = nn.Linear(inner_dim, sam_dim)
        self.alpha = nn.Parameter(torch.tensor(.01))
        self.position_z = nn.Parameter(torch.randn(64, inner_dim) * .01)
        self.position_x = nn.Parameter(torch.randn(256, inner_dim) * .01)
        if bidirectional:
            self.spec_q = nn.Linear(spectral_dim, inner_dim)
            self.sam_kv = nn.Linear(sam_dim, inner_dim)
            self.into_spectral = nn.MultiheadAttention(inner_dim, heads, batch_first=True)
            self.spec_out = nn.Linear(inner_dim, spectral_dim)
            self.beta = nn.Parameter(torch.tensor(.01))

    def forward(self, spectral, sam):
        if (spectral.ndim != 3 or sam.ndim != 3 or
                spectral.shape[:2] != sam.shape[:2] or
                spectral.shape[-1] != self.spectral_norm.normalized_shape[0] or
                sam.shape[-1] != self.sam_norm.normalized_shape[0] or
                spectral.shape[1] not in (64, 256)):
            raise ValueError('spectral/SAM grid contract mismatch')
        spec = self.spectral_norm(spectral)
        space = self.sam_norm(sam)
        position = (self.position_z if spectral.shape[1] == 64 else self.position_x)[None]
        q = self.sam_q(space) + position
        key = self.spectral_kv(spec) + position
        value = self.spectral_kv(spec)  # Value contains native spectral content.
        injected, _ = self.into_sam(q, key, value, need_weights=False)
        sam_updated = sam + self.alpha * self.sam_out(injected)
        if not self.bidirectional:
            return spectral, sam_updated
        rq = self.spec_q(spec) + position
        rkey = self.sam_kv(space) + position
        rvalue = self.sam_kv(space)  # Same pre-update snapshot in reverse direction.
        returned, _ = self.into_spectral(rq, rkey, rvalue, need_weights=False)
        spectral_updated = spectral + self.beta * self.spec_out(returned)
        return spectral_updated, sam_updated
