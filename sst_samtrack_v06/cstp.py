"""Twelve-token causal cross-frame propagation without boxes or score rules."""
import torch
from torch import nn


class CSTP(nn.Module):
    def __init__(self, groups=3, queries_per_group=4, dim=256, c_max=25):
        super().__init__()
        if groups != 3 or queries_per_group != 4:
            raise ValueError('v0.6 CSTP requires exactly 3 groups x 4 queries')
        self.groups, self.queries_per_group, self.dim = groups, queries_per_group, dim
        self.slots = nn.Parameter(torch.randn(groups, queries_per_group, dim) * .02)
        self.band_embed = nn.Embedding(c_max, dim)
        self.band_mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.visual = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, dim))
        self.spectral = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, dim))
        self.sam = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, dim))
        self.identity = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, dim))
        self.group_spectral = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.group_self = nn.MultiheadAttention(dim, 8, batch_first=True)
        layer = nn.TransformerDecoderLayer(dim, 8, dim*4, dropout=.1,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.step_decoder = nn.TransformerDecoder(layer, 2, nn.LayerNorm(dim))
        self.source = nn.Parameter(torch.zeros(5, 1, dim))

    def init_state(self, identity):
        if identity.ndim != 3 or identity.shape[1:] != (64, 128):
            raise ValueError('CSTP initial identity must be [B,64,128]')
        base = self.identity(identity).mean(1)
        return (self.slots[None] + base[:, None, None]).reshape(identity.shape[0], 12, self.dim)

    def step(self, groups, spectral, sam, identity, indices, previous):
        if groups.ndim != 4 or groups.shape[1:] != (3, 256, 512):
            raise ValueError('CSTP groups must be [B,3,256,512]')
        b = groups.shape[0]
        if (spectral.shape != (b,256,128) or sam.shape != (b,256,256) or
                identity.shape != (b,64,128) or indices.shape != (b,3,3) or
                previous.shape != (b,12,self.dim)):
            raise ValueError('CSTP source/state shape mismatch')
        if indices.dtype != torch.long or (indices < 0).any() or (indices >= self.band_embed.num_embeddings).any():
            raise ValueError('CSTP band identity indices invalid')
        band = self.band_mlp(self.band_embed(indices).mean(2))
        visual = self.visual(groups) + band[:, :, None]
        spectral_tokens = self.spectral(spectral)
        sam_tokens = self.sam(sam)
        identity_tokens = self.identity(identity)
        queries = self.slots[None] + band[:, :, None] + visual.mean(2)[:, :, None]
        queries = queries.reshape(b, 12, self.dim)
        group_spectral, _ = self.group_spectral(queries, spectral_tokens, spectral_tokens,
                                               need_weights=False)
        queries = queries + group_spectral
        across, _ = self.group_self(queries, queries, queries, need_weights=False)
        queries = queries + across
        memory = torch.cat((visual.reshape(b, 3*256, self.dim) + self.source[0],
                            spectral_tokens + self.source[1], sam_tokens + self.source[2],
                            identity_tokens + self.source[3], previous + self.source[4]), 1)
        return self.step_decoder(queries, memory)
