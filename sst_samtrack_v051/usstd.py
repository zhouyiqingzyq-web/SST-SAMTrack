"""E5 lightweight two/three-stage dense spectral-spatial-temporal decoder."""
import torch
from torch import nn


class _CrossBlock(nn.Module):
    def __init__(self, dim=256, heads=8):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(),
                                 nn.Linear(2 * dim, dim))

    def forward(self, query, memory, key_padding_mask=None):
        q = self.query_norm(query)
        k = self.memory_norm(memory)
        result, _ = self.cross(q, k, k, key_padding_mask=key_padding_mask,
                               need_weights=False)
        query = query + result
        return query + self.ffn(self.ffn_norm(query))


class LightweightUSSTD(nn.Module):
    """Read unaggregated source tokens and pair-aligned template; keep base residual."""

    def __init__(self, dim=256, heads=8, layers=2, groups=2):
        super().__init__()
        if dim % heads or layers not in (2, 3) or groups < 1:
            raise ValueError('USSTD dimension/depth/group contract mismatch')
        self.dim, self.layers, self.groups = dim, layers, groups
        self.base_map = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, dim))
        self.visual_map = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, dim))
        self.spectral_map = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, dim))
        self.native_map = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, dim))
        self.sam_map = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, dim))
        self.source_embedding = nn.Parameter(torch.randn(groups + 3, dim) * .02)
        self.template_source_embedding = nn.Parameter(torch.randn(groups + 2, dim) * .02)
        self.search_position = nn.Parameter(torch.randn(256, dim) * .01)
        self.template_position = nn.Parameter(torch.randn(64, dim) * .01)
        self.source_block = _CrossBlock(dim, heads)
        self.template_block = _CrossBlock(dim, heads)
        if layers == 3:
            self.state_map = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, dim))
            self.temporal_block = _CrossBlock(dim, heads)
        self.output = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 512))
        self.output_scale = nn.Parameter(torch.tensor(.01))

    def forward(self, pack, base, states=None):
        b, t, n, d = base.shape
        g = self.groups
        if (n != 256 or d != 512 or pack['groups'].shape != (b, t, g, n, 512) or
                pack['native_search'].shape != (b, t, n, 128) or
                pack['spectral'].shape != (b, t, n, 128) or
                pack['sam_search'].shape != (b, t, n, 256) or
                pack['template_visual'].shape != (b, t, g, 64, 512) or
                pack['template_spectral'].shape != (b, t, 64, 128) or
                pack['sam_template'].shape != (b, t, 64, 256)):
            raise ValueError('USSTD source/template tensor contract mismatch')
        visual = self.visual_map(pack['groups']).permute(0, 1, 3, 2, 4)
        native = self.native_map(pack['native_search'])[:, :, :, None]
        fused_spectral = self.spectral_map(pack['spectral'])[:, :, :, None]
        sam = self.sam_map(pack['sam_search'])[:, :, :, None]
        # spectral is the existing low+ViPT fusion, not a second pure ViPT branch.
        source = torch.cat((visual, native, fused_spectral, sam), 3)
        source = source + self.source_embedding[None, None, None]
        query = self.base_map(base) + self.search_position[None, None]
        query = self.source_block(query.reshape(b * t * n, 1, self.dim),
                                  source.reshape(b * t * n, g + 3, self.dim))
        query = query.reshape(b * t, n, self.dim)
        visual_z = self.visual_map(pack['template_visual'])
        spectral_z = self.spectral_map(pack['template_spectral'])[:, :, None]
        sam_z = self.sam_map(pack['sam_template'])[:, :, None]
        memory_z = torch.cat((visual_z, spectral_z, sam_z), 2)
        memory_z = memory_z + self.template_source_embedding[None, None, :, None]
        memory_z = memory_z + self.template_position[None, None, None]
        memory_z = memory_z.reshape(b * t, (g + 2) * 64, self.dim)
        query = self.template_block(query, memory_z)
        if self.layers == 3:
            if states is None or states[0].shape[:3] != (b, t, g):
                raise ValueError('third USSTD layer requires updated recurrent states')
            visual_state, spectral_state = states
            if (visual_state.shape[-2:] != (4, 512) or
                    spectral_state.shape != (b, t, g, 4, 128)):
                raise ValueError('USSTD recurrent state layout mismatch')
            memory_h = self.state_map(torch.cat((visual_state, spectral_state), -1))
            query = self.temporal_block(query, memory_h.reshape(b * t, g * 4, self.dim))
        delta = self.output(query).reshape(b, t, n, 512)
        return base + self.output_scale * delta
