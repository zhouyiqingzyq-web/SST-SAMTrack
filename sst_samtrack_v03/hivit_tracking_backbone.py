"""Tracking HiViT with optional hooks *inside* pretrained joint main blocks.

With no hook this follows BaseBackbone.forward_features exactly. The class
retains the original HiViT module and state-dict names under ``backbone``.
"""
from __future__ import annotations

from torch import nn

from lib.models.csstrack.hivit import hivit_base
from lib.models.csstrack.utils import combine_tokens, recover_tokens


class TrackingHiViT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.MODEL.BACKBONE.STRIDE != 16:
            raise ValueError("Audited AQATrack HiViT requires stride 16")
        self.backbone = hivit_base(drop_path_rate=cfg.TRAIN.DROP_PATH_RATE)
        self.backbone.finetune_track(cfg)

    def encode_template_stem(self, template):
        """Independent Z tokens, before any Z-X joint attention."""
        net = self.backbone
        z = net.patch_embed(template)
        for block in net.blocks[:-net.num_main_blocks]:
            z = block(z)
        return z[..., 0, 0, :] + net.pos_embed_z

    def forward(self, template, search, hook=None, template_stem=None):
        net = self.backbone
        z = net.patch_embed(template) if template_stem is None else None
        x = net.patch_embed(search)
        for block in net.blocks[:-net.num_main_blocks]:
            x = block(x)
            if z is not None:
                z = block(z)
        z = (z[..., 0, 0, :] + net.pos_embed_z) if z is not None else template_stem
        x = x[..., 0, 0, :]
        x += net.pos_embed_x
        if z.shape != (x.shape[0], net.pos_embed_z.shape[1], net.embed_dim):
            raise ValueError("cached template stem has wrong batch/token/dim")
        nz, nx = net.pos_embed_z.shape[1], net.pos_embed_x.shape[1]
        joint = net.pos_drop(combine_tokens(z, x, mode=net.cat_mode))
        for index, block in enumerate(net.blocks[-net.num_main_blocks:]):
            if hook is not None:
                joint = hook(index, joint, nz, nx, net.cat_mode)
            joint = block(joint)
        return net.norm_(recover_tokens(joint, nz, nx, mode=net.cat_mode))

    def train(self, mode=True):
        super().train(mode)
        if not any(p.requires_grad for p in self.backbone.parameters()):
            self.backbone.eval()
        return self
