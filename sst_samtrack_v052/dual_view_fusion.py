"""R2b dense, template-conditioned wide-grid fusion component.

The R2b model calls this after its shared local encoder and lightweight wide
native encoder. It retains an output at every context grid cell.
"""
import math

import torch
from torch import nn

from .dual_view_geometry import align_local_to_context, image_grid_in_crop


def _fourier_position(image_xy, bands=4):
    if image_xy.shape[-1] != 2 or bands < 1:
        raise ValueError('expected image xy and positive Fourier band count')
    frequencies = image_xy.new_tensor([2. ** i for i in range(bands)])
    angles = 2 * math.pi * image_xy[..., None] * frequencies
    return torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(-2)


class TemplateConditionedWideFusion(nn.Module):
    """Map 128-D wide native tokens and 512-D local tokens to a 512-D wide grid.

    The template retains all 64 native spatial tokens. Cross-attention makes
    each wide cell template-conditioned. Local content is geometrically
    resampled, then contributes only where observed in both views. No
    confidence threshold or candidate selection is applied.
    """

    def __init__(self, native_dim=128, local_dim=512, inner_dim=256,
                 output_dim=512, heads=8):
        super().__init__()
        if inner_dim % heads:
            raise ValueError('inner dimension must be divisible by head count')
        self.wide_norm = nn.LayerNorm(native_dim)
        self.template_norm = nn.LayerNorm(native_dim)
        self.local_norm = nn.LayerNorm(local_dim)
        self.wide_in = nn.Linear(native_dim, inner_dim)
        self.template_in = nn.Linear(native_dim, inner_dim)
        self.local_in = nn.Linear(local_dim, inner_dim)
        self.image_position = nn.Linear(4 * 4, inner_dim, bias=False)
        self.template_position = nn.Linear(4 * 4, inner_dim, bias=False)
        self.source_embed = nn.Parameter(torch.zeros(3, inner_dim))
        self.template_attention = nn.MultiheadAttention(inner_dim, heads,
                                                         batch_first=True)
        self.attn_norm = nn.LayerNorm(inner_dim)
        self.ffn = nn.Sequential(nn.Linear(inner_dim, inner_dim * 4), nn.GELU(),
                                 nn.Linear(inner_dim * 4, inner_dim))
        self.ffn_norm = nn.LayerNorm(inner_dim)
        self.wide_out = nn.Linear(inner_dim, output_dim)
        self.local_delta = nn.Sequential(nn.Linear(inner_dim * 2, inner_dim),
                                         nn.GELU(), nn.Linear(inner_dim, output_dim))

    def forward(self, wide_native, template_native, local_grid,
                local_extent, wide_extent, local_valid=None,
                wide_valid=None, template_valid=None,
                local_flipped=None, wide_flipped=None):
        if (wide_native.ndim != 3 or template_native.ndim != 3 or
                local_grid.ndim != 4 or wide_native.shape[0] != local_grid.shape[0] or
                template_native.shape[0] != local_grid.shape[0]):
            raise ValueError('dual-view batch/token shape mismatch')
        b, n, _ = wide_native.shape
        side = math.isqrt(n)
        template_side = math.isqrt(template_native.shape[1])
        if side * side != n or template_side * template_side != template_native.shape[1]:
            raise ValueError('native tokens must form square dense grids')
        if local_grid.shape[1] != self.local_norm.normalized_shape[0]:
            raise ValueError('local feature channel count mismatch')
        if wide_valid is not None and wide_valid.shape != (b, 1, side, side):
            raise ValueError('wide_valid must be [B,1,Hw,Ww]')
        if template_valid is not None and template_valid.shape != (b, template_native.shape[1]):
            raise ValueError('template_valid must be [B,Nz]')
        if template_valid is not None and not bool(torch.all(template_valid.any(-1))):
            raise ValueError('each template requires an observed spatial token')
        wide_xy = image_grid_in_crop(wide_extent, (side, side), wide_flipped)
        local_flat = local_grid.flatten(2).transpose(1, 2)
        local_inner = self.local_in(self.local_norm(local_flat))
        local_inner = local_inner.transpose(1, 2).reshape(b, -1, *local_grid.shape[-2:])
        aligned, available = align_local_to_context(
            local_inner, local_extent, wide_extent, (side, side), local_valid,
            local_flipped=local_flipped, context_flipped=wide_flipped)
        local_tokens = aligned.flatten(2).transpose(1, 2) + self.source_embed[1]
        wide = self.wide_in(self.wide_norm(wide_native)) + self.source_embed[0]
        wide = wide + self.image_position(_fourier_position(wide_xy).reshape(b, n, -1))
        template_axis = (torch.arange(template_side, device=wide.device,
                                      dtype=wide.dtype) + .5) / template_side
        ty, tx = torch.meshgrid(template_axis, template_axis, indexing='ij')
        template_xy = torch.stack((tx, ty), -1)[None].expand(b, -1, -1, -1)
        template = self.template_in(self.template_norm(template_native)) + self.source_embed[2]
        template = template + self.template_position(
            _fourier_position(template_xy).reshape(b, -1, 16))
        update, _ = self.template_attention(
            wide, template, template,
            key_padding_mask=(~template_valid.bool() if template_valid is not None else None),
            need_weights=False)
        wide = self.attn_norm(wide + update)
        wide = self.ffn_norm(wide + self.ffn(wide))
        wide_output = self.wide_out(wide)
        local_update = self.local_delta(torch.cat((wide, local_tokens), -1))
        output = wide_output + local_update * available.flatten(2).transpose(1, 2).to(wide.dtype)
        if wide_valid is not None:
            output = output * wide_valid.flatten(2).transpose(1, 2).to(output.dtype)
            available = available & wide_valid.bool()
        return output.transpose(1, 2).reshape(b, -1, side, side), available
