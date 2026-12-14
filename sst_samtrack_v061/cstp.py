"""Optional template-conditioned, causal 12-token multi-source CSTP."""
import torch
from torch import nn


def _layer(dim, heads, dropout):
    return nn.TransformerDecoderLayer(
        d_model=dim, nhead=heads, dim_feedforward=4 * dim,
        dropout=dropout, activation='gelu', batch_first=True, norm_first=True)


class EnhancedCSTP(nn.Module):
    def __init__(self, dim=256, heads=8, spatial_depth=1, temporal_depth=1,
                 dropout=.1):
        super().__init__()
        if spatial_depth < 1 or temporal_depth < 1:
            raise ValueError('CSTP requires at least one layer in each stage')
        self.queries = nn.Parameter(torch.randn(1, 3, 4, dim) * .02)
        self.template_attention = nn.MultiheadAttention(dim, heads, dropout=dropout,
                                                        batch_first=True)
        self.search_attention = nn.MultiheadAttention(dim, heads, dropout=dropout,
                                                      batch_first=True)
        self.group_attention = nn.MultiheadAttention(dim, heads, dropout=dropout,
                                                     batch_first=True)
        self.spatial = nn.ModuleList(_layer(dim, heads, dropout)
                                     for _ in range(spatial_depth))
        self.temporal = nn.ModuleList(_layer(dim, heads, dropout)
                                      for _ in range(temporal_depth))
        self.norm = nn.LayerNorm(dim)

    def init_state(self, native_template):
        if native_template.ndim != 3 or native_template.shape[1:] != (64, 128):
            raise ValueError('stable Native Template must be [B,64,128]')
        return self.queries.expand(native_template.shape[0], -1, -1, -1).reshape(
            native_template.shape[0], 12, -1)

    def step(self, aligned, previous):
        """aligned is FeatureAlignment output for the current pair only."""
        b = previous.shape[0]
        if previous.shape != (b, 12, 256):
            raise ValueError('previous CSTP state must be [B,12,256]')
        group_queries = []
        for group in range(3):
            q = self.queries[:, group].expand(b, -1, -1)
            template = torch.cat((aligned['visual_template'][group],
                                  aligned['native_template'], aligned['vipt_template'],
                                  aligned['sam_template']), 1)
            target, _ = self.template_attention(q, template, template, need_weights=False)
            q = q + target
            spatial = aligned['visual_search'][group]
            target, _ = self.search_attention(q, spatial, spatial, need_weights=False)
            group_queries.append(q + target)
        q = torch.cat(group_queries, 1)
        complement, _ = self.group_attention(q, q, q, need_weights=False)
        q = q + complement
        # Preserve distinct source paths; temporal tokens are intentionally
        # excluded from this spatial memory and used in the temporal stage.
        spatial_memory = torch.cat((aligned['search'], aligned['template'][:, :384]), 1)
        for layer in self.spatial:
            q = layer(q, spatial_memory)
        temporal_memory = torch.cat((previous, aligned['native_template']), 1)
        for layer in self.temporal:
            q = layer(q, temporal_memory)
        return self.norm(q)
