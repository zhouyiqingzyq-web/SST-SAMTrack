"""Synchronous HiViT/ViPT/SAM interaction at actual Hiera stage boundaries."""
import torch
from torch import nn


class StagedSAM:
    """Stateless runner around the same frozen Hiera/FPN modules used by SAMSpatialPrior."""
    def __init__(self, prior):
        self.prior = prior
        ends = list(prior.trunk.stage_ends)
        if len(ends) != 4 or ends[:3] != [0, 2, 9]:
            raise ValueError('P3 requires audited SAM2.1 Tiny Hiera [0,2,9,11] stages')

    def prepare(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError('SAM dynamic group must have three real bands')
        trunk = self.prior.trunk
        x = trunk.patch_embed((image-self.prior.pixel_mean)/self.prior.pixel_std)
        return x + trunk._get_pos_embed(x.shape[1:3]), []

    def run(self, x, outputs, start, end):
        trunk = self.prior.trunk
        for index in range(start, end):
            x = trunk.blocks[index](x)
            if index in trunk.stage_ends:
                outputs.append(x.permute(0, 3, 1, 2))
        return x, outputs

    def replace_last(self, x, outputs):
        if not outputs:
            raise ValueError('cannot inject before a Hiera stage output')
        outputs[-1] = x.permute(0, 3, 1, 2)
        return x, outputs

    def finish(self, outputs):
        if len(outputs) != 4:
            raise ValueError('Hiera/FPN requires all four actual stage outputs')
        pyramid, _ = self.prior.neck(outputs)
        feature = pyramid[2]
        return feature.flatten(2).transpose(1, 2)


class BSSAStage(nn.Module):
    """Read one snapshot, then update three streams together."""
    def __init__(self, sam_dim, groups=3, dim=256, heads=8, use_band_identity=False):
        super().__init__()
        self.groups = groups
        self.use_band_identity = use_band_identity
        if use_band_identity:
            self.band_embed = nn.Embedding(25, dim)
            self.band_identity = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.visual_in = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, dim))
        self.spectral_in = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, dim))
        self.sam_in = nn.Sequential(nn.LayerNorm(sam_dim), nn.Linear(sam_dim, dim))
        self.h_context = nn.Linear(128, dim)
        self.a_context = nn.Linear(128, dim)
        self.group_embed = nn.Parameter(torch.zeros(groups, 1, dim))
        self.source_embed = nn.Parameter(torch.zeros(2, 1, dim))
        self.s_to_v = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.s_to_a = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.va_to_s = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.visual_out = nn.Linear(dim, 512)
        self.spectral_out = nn.Linear(dim, 768)
        self.sam_out = nn.Linear(dim, sam_dim)
        self.v_ffn = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 1024), nn.GELU(), nn.Linear(1024, 512))
        self.s_ffn = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 1536), nn.GELU(), nn.Linear(1536, 768))
        self.a_ffn = nn.Sequential(nn.LayerNorm(sam_dim), nn.Linear(sam_dim, 2*sam_dim), nn.GELU(), nn.Linear(2*sam_dim, sam_dim))
        self.v_norm = nn.LayerNorm(512)
        self.s_norm = nn.LayerNorm(768)
        self.a_norm = nn.LayerNorm(sam_dim)
        self.scale_v = nn.Parameter(torch.tensor(.01))
        self.scale_s = nn.Parameter(torch.tensor(.01))
        self.scale_a = nn.Parameter(torch.tensor(.01))

    def forward(self, visual, spectral, sam, h_context, a_context,
                hivit_indices=None, sam_indices=None):
        if visual.ndim != 4 or visual.shape[1] != self.groups or visual.shape[-1] != 512:
            raise ValueError('BSSA visual group contract mismatch')
        b, g, n, _ = visual.shape
        if (spectral.shape != (b, n, 768) or h_context.shape != (b, n, 128) or
                a_context.shape != (b, n, 128) or sam.shape[0] != b):
            raise ValueError('BSSA spectral/SAM/context contract mismatch')
        # All three deltas read these same immutable input snapshots.
        v0, s0, a0 = visual, spectral, sam
        v = self.visual_in(v0) + self.group_embed[None]
        s = self.spectral_in(s0)
        a = self.sam_in(a0)
        if self.use_band_identity:
            if hivit_indices.shape != (b, g, 3) or sam_indices.shape != (b, 3):
                raise ValueError('BSSA band identity shape mismatch')
            v = v + self.band_identity(self.band_embed(hivit_indices).mean(2))[:, :, None]
            a = a + self.band_identity(self.band_embed(sam_indices).mean(1))[:, None]
        s_h = s + self.h_context(h_context)
        s_a = s + self.a_context(a_context)
        dv, _ = self.s_to_v(v.reshape(b, g*n, -1), s_h, s_h, need_weights=False)
        da, _ = self.s_to_a(a, s_a, s_a, need_weights=False)
        memory = torch.cat((v.reshape(b, g*n, -1) + self.source_embed[0],
                            a + self.source_embed[1]), 1)
        ds, _ = self.va_to_s(s, memory, memory, need_weights=False)
        visual = v0 + self.scale_v * self.visual_out(dv.reshape(b, g, n, -1))
        spectral = s0 + self.scale_s * self.spectral_out(ds)
        sam = a0 + self.scale_a * self.sam_out(da)
        return (visual + self.v_ffn(self.v_norm(visual)),
                spectral + self.s_ffn(self.s_norm(spectral)),
                sam + self.a_ffn(self.a_norm(sam)))
