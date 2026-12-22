"""E4c standard cross-source BSSI on the existing two HiViT stage hooks."""
import torch
from torch import nn


class CrossStageBSSI(nn.Module):
    """Concurrent visual←spectral and ViPT←grouped-visual updates."""

    def __init__(self, groups=2, inner_dim=128, heads=4):
        super().__init__()
        if inner_dim % heads:
            raise ValueError('BSSI inner dimension must divide heads')
        self.groups = groups
        self.track_norm = nn.LayerNorm(512)
        self.spec_norm = nn.LayerNorm(128)
        self.vit_norm = nn.LayerNorm(768)
        self.visual_q = nn.Linear(512, inner_dim)
        self.spec_kv = nn.Linear(128, inner_dim)
        self.forward_attn = nn.MultiheadAttention(inner_dim, heads, batch_first=True)
        self.visual_out = nn.Linear(inner_dim, 512)
        self.vit_q = nn.Linear(768, inner_dim)
        self.visual_kv = nn.Linear(512, inner_dim)
        self.group_embed = nn.Parameter(torch.randn(groups, inner_dim) * .02)
        self.reverse_attn = nn.MultiheadAttention(inner_dim, heads, batch_first=True)
        self.vit_out = nn.Linear(inner_dim, 768)
        self.alpha = nn.Parameter(torch.tensor(.01))
        self.beta = nn.Parameter(torch.tensor(.01))

    def forward(self, grouped_track, shared_spectral, vit_tokens):
        b, g, n, d = grouped_track.shape
        if (g != self.groups or d != 512 or
                shared_spectral.shape != (b, n, 128) or
                vit_tokens.shape != (b, n, 768)):
            raise ValueError('cross BSSI joint token contract mismatch')
        track = self.track_norm(grouped_track)
        spectrum = self.spec_norm(shared_spectral)
        q = self.visual_q(track).reshape(b * g, n, -1)
        kv = self.spec_kv(spectrum).repeat_interleave(g, 0)
        forward, _ = self.forward_attn(q, kv, kv, need_weights=False)
        visual_new = grouped_track + self.alpha * self.visual_out(
            forward.reshape(b, g, n, -1))
        # Reverse direction reads the original stage snapshot, including all
        # group identities, before either update is applied.
        reverse_q = self.vit_q(self.vit_norm(vit_tokens)).reshape(b * n, 1, -1)
        reverse_kv = self.visual_kv(track).permute(0, 2, 1, 3)
        reverse_kv = reverse_kv + self.group_embed[None, None]
        reverse_kv = reverse_kv.reshape(b * n, g, -1)
        reverse, _ = self.reverse_attn(reverse_q, reverse_kv, reverse_kv,
                                       need_weights=False)
        vit_new = vit_tokens + self.beta * self.vit_out(reverse.reshape(b, n, -1))
        return visual_new, vit_new
