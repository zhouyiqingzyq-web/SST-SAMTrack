"""Standard PyTorch decoder with staged or uniform multi-source memory."""
import torch
from torch import nn

from .structures import FeaturePack


def _adapter(input_dim, dim):
    return nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, dim))


class FeatureAlignment(nn.Module):
    """A single normalized 256-D vocabulary for USSTD and optional CSTP."""
    def __init__(self, dim=256):
        super().__init__()
        self.hivit = _adapter(512, dim)
        self.native = _adapter(128, dim)
        self.vipt = _adapter(128, dim)
        self.sam = _adapter(256, dim)
        self.temporal = _adapter(256, dim)
        self.band_embed = nn.Embedding(25, 64)
        self.band_projection = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, dim))
        self.group_embed = nn.Embedding(4, dim)
        self.source_embed = nn.Embedding(5, dim)
        self.role_embed = nn.Embedding(3, dim)  # Search, Template, Temporal
        self.search_position = nn.Parameter(torch.zeros(1, 256, dim))
        self.template_position = nn.Parameter(torch.zeros(1, 64, dim))
        self.temporal_slot = nn.Parameter(torch.zeros(1, 12, dim))
        for p in (self.search_position, self.template_position, self.temporal_slot):
            nn.init.trunc_normal_(p, std=.02)

    def _tokens(self, tokens, adapter, source, role, position, band=None, group=None):
        out = adapter(tokens) + self.source_embed.weight[source] + self.role_embed.weight[role]
        if position is not None:
            out = out + position
        if band is not None:
            out = out + self.band_projection(self.band_embed(band).flatten(-2))[:, None]
        if group is not None:
            out = out + self.group_embed.weight[group]
        return out

    def forward(self, pack: FeaturePack, temporal):
        pack.validate()
        b = pack.hivit_search.shape[0]
        if temporal is None or temporal.shape != (b, 12, 256):
            raise ValueError('all 12 causal temporal tokens are required')
        visual_search = [self._tokens(pack.hivit_search[:, i], self.hivit, 0, 0,
                                       self.search_position, pack.hivit_indices[:, i], i)
                         for i in range(3)]
        visual_template = [self._tokens(pack.hivit_template[:, i], self.hivit, 0, 1,
                                         self.template_position, pack.hivit_indices[:, i], i)
                           for i in range(3)]
        native_search = self._tokens(pack.native_search, self.native, 1, 0, self.search_position)
        vipt_search = self._tokens(pack.vipt_search, self.vipt, 2, 0, self.search_position)
        sam_search = self._tokens(pack.sam_search, self.sam, 3, 0,
                                  self.search_position, pack.sam_indices, 3)
        native_template = self._tokens(pack.native_template, self.native, 1, 1,
                                        self.template_position)
        vipt_template = self._tokens(pack.vipt_template, self.vipt, 2, 1,
                                      self.template_position)
        sam_template = self._tokens(pack.sam_template, self.sam, 3, 1,
                                     self.template_position, pack.sam_indices, 3)
        temporal_tokens = self._tokens(temporal, self.temporal, 4, 2, self.temporal_slot)
        search = torch.cat([*visual_search, native_search, vipt_search, sam_search], 1)
        template = torch.cat([native_template, *visual_template, vipt_template,
                              sam_template, temporal_tokens], 1)
        if search.shape != (b, 1536, 256) or template.shape != (b, 396, 256):
            raise AssertionError('multi-source memory contract mismatch')
        return dict(search=search, template=template, all=torch.cat((search, template), 1),
                    visual_search=visual_search, visual_template=visual_template,
                    native_search=native_search, native_template=native_template,
                    vipt_search=vipt_search, vipt_template=vipt_template,
                    sam_search=sam_search, sam_template=sam_template,
                    temporal=temporal_tokens)


class ProgressiveUSSTD(nn.Module):
    """Six independent pre-norm decoder layers, in uniform or 2+2+2 mode."""
    def __init__(self, dim=256, heads=8, stage_depths=(2, 2, 2),
                 dropout=.1, mode='progressive', aggregate=True):
        super().__init__()
        if mode not in ('progressive', 'uniform') or len(stage_depths) != 3 or any(
                d < 0 for d in stage_depths) or sum(stage_depths) < 1:
            raise ValueError('invalid USSTD mode or stage depths')
        self.mode, self.stage_depths, self.aggregate_outputs = mode, tuple(stage_depths), aggregate
        self.align = FeatureAlignment(dim)
        self.query = _adapter(3 * 512, dim)
        self.layers = nn.ModuleList(nn.TransformerDecoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True)
            for _ in range(sum(stage_depths)))
        self.stage_norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        self.aggregate = nn.Linear(3 * dim, dim)
        nn.init.zeros_(self.aggregate.weight)
        nn.init.zeros_(self.aggregate.bias)
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, pack: FeaturePack, temporal, return_stages=False):
        memory = self.align(pack, temporal)
        b = pack.hivit_search.shape[0]
        q = self.query(pack.hivit_search.permute(0, 2, 1, 3).reshape(b, 256, -1))
        q = q + self.align.search_position
        stages = []
        layer_index = 0
        for stage, count in enumerate(self.stage_depths):
            source = memory['all'] if self.mode == 'uniform' else (
                memory['search'], memory['template'], memory['all'])[stage]
            for _ in range(count):
                q = self.layers[layer_index](q, source)
                layer_index += 1
            stages.append(self.stage_norms[stage](q))
        if self.aggregate_outputs:
            q = q + self.aggregate(torch.cat(stages, -1))
        result = self.output_norm(q)
        return (result, stages) if return_stages else result
