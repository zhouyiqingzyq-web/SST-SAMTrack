"""Thin staged interface over the inherited tracking HiViT computation."""
from __future__ import annotations

from sst_samtrack_v03.hivit_tracking_backbone import TrackingHiViT
from lib.models.csstrack.utils import combine_tokens, recover_tokens


class StagedTrackingHiViT(TrackingHiViT):
    def prepare_joint(self, search, template_stem):
        net = self.backbone
        x = net.patch_embed(search)
        for block in net.blocks[:-net.num_main_blocks]:
            x = block(x)
        x = x[..., 0, 0, :] + net.pos_embed_x
        if template_stem.shape != (x.shape[0], net.pos_embed_z.shape[1], net.embed_dim):
            raise ValueError("template HiViT stem shape mismatch")
        return net.pos_drop(combine_tokens(template_stem, x, mode=net.cat_mode))

    def run_range(self, joint, start, end):
        net = self.backbone
        if not (0 <= start <= end <= net.num_main_blocks):
            raise ValueError("HiViT main-block stage range invalid")
        for block in net.blocks[-net.num_main_blocks:][start:end]:
            joint = block(joint)
        return joint

    def finish(self, joint):
        net = self.backbone
        nz, nx = net.pos_embed_z.shape[1], net.pos_embed_x.shape[1]
        return net.norm_(recover_tokens(joint, nz, nx, mode=net.cat_mode))
