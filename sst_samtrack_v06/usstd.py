"""Dense multi-source search decoder and anchor-free prediction head."""
import torch
from torch import nn


class USSTD(nn.Module):
    def __init__(self, groups=3, dim=256, depth=2, heads=8, dropout=.1,
                 use_band_identity=False):
        super().__init__()
        self.groups = groups
        self.dim = dim
        self.use_band_identity = use_band_identity
        if use_band_identity:
            self.band_embed = nn.Embedding(25, 512)
            self.band_identity = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512))
        self.visual = nn.Sequential(nn.LayerNorm(groups * 512), nn.Linear(groups * 512, dim))
        self.native = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, dim))
        self.vipt = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, dim))
        self.sam = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, dim))
        self.identity = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, dim))
        self.temporal = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, dim))
        self.source = nn.Parameter(torch.zeros(5, 1, dim))
        self.position = nn.Parameter(torch.zeros(1, 256, dim))
        layer = nn.TransformerDecoderLayer(d_model=dim, nhead=heads,
                                           dim_feedforward=dim * 4, dropout=dropout,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=depth, norm=nn.LayerNorm(dim))
        nn.init.trunc_normal_(self.position, std=.02)

    def forward(self, visual, native, vipt, sam, identity, temporal=None,
                band_indices=None):
        """visual [B,G,256,512]; native/ViPT [B,256,128]; sam [B,256,256]."""
        if visual.ndim != 4 or visual.shape[1:] != (self.groups, 256, 512):
            raise ValueError('USSTD visual shape must be [B,G,256,512]')
        b = visual.shape[0]
        if native.shape != (b, 256, 128) or vipt.shape != native.shape or sam.shape != (b, 256, 256):
            raise ValueError('USSTD native/ViPT/SAM spatial contract mismatch')
        if identity.shape != (b, 64, 128):
            raise ValueError('USSTD stable template identity must be [B,64,128]')
        if temporal is not None and (temporal.ndim != 3 or temporal.shape[0] != b or
                                     temporal.shape[2] != 256):
            raise ValueError('USSTD temporal token contract mismatch')
        if self.use_band_identity:
            if band_indices is None or band_indices.shape != (b, self.groups, 3):
                raise ValueError('USSTD real-band identity shape mismatch')
            visual = visual + self.band_identity(self.band_embed(band_indices).mean(2))[:, :, None]
        query = self.visual(visual.permute(0, 2, 1, 3).reshape(b, 256, -1)) + self.position
        sources = [self.native(native), self.vipt(vipt), self.sam(sam), self.identity(identity)]
        memory = torch.cat([part + self.source[i] for i, part in enumerate(sources)] +
                           ([] if temporal is None else [self.temporal(temporal) + self.source[4]]), 1)
        return self.decoder(query, memory)


def _tower(dim):
    return nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GroupNorm(32, dim), nn.GELU(),
                         nn.Conv2d(dim, dim, 3, padding=1), nn.GroupNorm(32, dim), nn.GELU())


class DenseCenterHead(nn.Module):
    """One box from one score/size/offset map; GT center may supervise regression."""
    def __init__(self, dim=256, grid=16):
        super().__init__()
        self.grid = grid
        self.score_tower = _tower(dim)
        self.size_tower = _tower(dim)
        self.offset_tower = _tower(dim)
        self.score = nn.Conv2d(dim, 1, 1)
        self.size = nn.Conv2d(dim, 2, 1)
        self.offset = nn.Conv2d(dim, 2, 1)

    def forward(self, tokens, gt_center=None):
        b, n, dim = tokens.shape
        if n != self.grid ** 2:
            raise ValueError('head token grid mismatch')
        grid = tokens.transpose(1, 2).reshape(b, dim, self.grid, self.grid)
        score = self.score(self.score_tower(grid)).sigmoid().clamp(1e-4, 1-1e-4)
        size = self.size(self.size_tower(grid)).sigmoid()
        offset = self.offset(self.offset_tower(grid)).sigmoid()
        output = dict(score_map=score, size_map=size, offset_map=offset,
                      pred_boxes=self.decode_maps(score, size, offset))
        if gt_center is not None:
            if gt_center.shape != (b, 2):
                raise ValueError('GT center must be [B,2]')
            index = (gt_center.clamp(0, 1-1e-7) * self.grid).long()
            flat = index[:, 1] * self.grid + index[:, 0]
            output['pred_boxes_gt'] = self.decode_maps(score, size, offset, flat)
        return output

    def decode_maps(self, score, size, offset, index=None):
        b = score.shape[0]
        if index is None:
            index = score.flatten(1).argmax(-1)
        if index.shape != (b,):
            raise ValueError('head index shape mismatch')
        gather = index[:, None, None].expand(-1, 2, 1)
        extent = size.flatten(2).gather(2, gather).squeeze(-1)
        subpixel = offset.flatten(2).gather(2, gather).squeeze(-1)
        center = torch.stack((index % self.grid, index // self.grid), -1).to(size.dtype)
        return torch.cat(((center + subpixel) / self.grid, extent), -1)

    def decode(self, output, use_hann=False):
        if use_hann:
            raise ValueError('v0.6 does not use a Hann window')
        return self.decode_maps(output['score_map'], output['size_map'], output['offset_map'])
