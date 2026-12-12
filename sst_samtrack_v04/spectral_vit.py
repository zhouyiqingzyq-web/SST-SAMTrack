"""Dense ViPT tracking blocks on adapted native spectral Z/X tokens.

The inherited CSSTrack CEBlock is the same pre-norm Attention/MLP state
contract as the audited ViPT checkpoint when CE and optional TMoE are off.
The RGB patch embedding and original HSI prompt are deliberately excluded.
"""
from __future__ import annotations

from functools import partial
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from lib.models.layers.attn_blocks import CEBlock


class SpectralViTEncoder(nn.Module):
    def __init__(self, spectral_dim=128, depth=4, frozen_blocks=True):
        super().__init__()
        if depth not in (4, 12):
            raise ValueError("audited ViPT candidates require 4 or 12 prefix blocks")
        self.depth = depth
        self.frozen_blocks = frozen_blocks
        self.input_map = nn.Sequential(nn.LayerNorm(spectral_dim),
                                       nn.Linear(spectral_dim, 768), nn.LayerNorm(768))
        self.pos_embed_z = nn.Parameter(torch.zeros(1, 64, 768))
        self.pos_embed_x = nn.Parameter(torch.zeros(1, 256, 768))
        self.blocks = nn.ModuleList(
            CEBlock(768, 12, mlp_ratio=4., qkv_bias=True,
                    norm_layer=partial(nn.LayerNorm, eps=1e-6),
                    keep_ratio_search=1.0) for _ in range(depth))
        # Original final norm is trained after all 12 blocks. A four-block
        # prefix uses a new trainable terminal norm with explicit provenance.
        self.norm = nn.LayerNorm(768, eps=1e-6)
        if frozen_blocks:
            for block in self.blocks:
                for parameter in block.parameters():
                    parameter.requires_grad_(False)

    def prepare(self, template, search):
        if template.ndim != 3 or search.ndim != 3 or template.shape[1] != 64 or search.shape[1] != 256:
            raise ValueError("spectral ViT expects dense 64+256 direct tokens")
        return torch.cat((self.input_map(template) + self.pos_embed_z,
                          self.input_map(search) + self.pos_embed_x), dim=1)

    def run_range(self, tokens, start, end):
        if not (0 <= start <= end <= self.depth) or tokens.shape[1:] != (320, 768):
            raise ValueError("spectral ViT stage/token range mismatch")
        batch = tokens.shape[0]
        z_index = torch.arange(64, device=tokens.device)[None].expand(batch, -1)
        x_index = torch.arange(256, device=tokens.device)[None].expand(batch, -1)
        for index in range(start, end):
            tokens, z_index, x_index, removed, _ = self.blocks[index](
                tokens, z_index, x_index, keep_ratio_search=1.0)
            if removed is not None or tokens.shape[1] != 320:
                raise RuntimeError("ViPT CE pruning changed dense token layout")
        return tokens

    def finish(self, tokens):
        return self.norm(tokens)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen_blocks:
            self.blocks.eval()
        return self


def load_vipt_blocks(encoder, checkpoint_path, report_path=None):
    """Strict allowlist for semantically identical ViPT ViT blocks/positions."""
    path = Path(checkpoint_path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("net"), dict):
        raise ValueError("ViPT checkpoint requires tensor net state")
    source = checkpoint["net"]
    records = []
    for index, block in enumerate(encoder.blocks):
        own = block.state_dict()
        expected = {}
        for key, target in own.items():
            source_key = "backbone.blocks.{}.{}".format(index, key)
            value = source.get(source_key)
            if not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError("ViPT block mismatch {}: source {} target {}".format(
                    source_key, None if value is None else tuple(value.shape), tuple(target.shape)))
            expected[key] = value
            records.append(dict(source=source_key, target="spectral_vit.blocks.{}.{}".format(index, key),
                                shape=list(value.shape), dtype=str(value.dtype), status="loaded"))
        block.load_state_dict(expected, strict=True)
        for key, value in expected.items():
            if not torch.equal(block.state_dict()[key].cpu(), value):
                raise AssertionError("ViPT post-load mismatch: " + key)
    for name in ("pos_embed_z", "pos_embed_x"):
        source_key = "backbone." + name
        value = source.get(source_key)
        target = getattr(encoder, name)
        if not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError("ViPT position mismatch: " + source_key)
        with torch.no_grad():
            target.copy_(value)
        if not torch.equal(target.detach().cpu(), value):
            raise AssertionError("ViPT position post-load mismatch: " + name)
        records.append(dict(source=source_key, target="spectral_vit." + name,
                            shape=list(value.shape), dtype=str(value.dtype), status="loaded"))
    if encoder.depth == 12:
        norm_state = {}
        for key, target in encoder.norm.state_dict().items():
            source_key = "backbone.norm." + key
            value = source.get(source_key)
            if not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError("ViPT terminal norm mismatch: " + source_key)
            norm_state[key] = value
            records.append(dict(source=source_key, target="spectral_vit.norm." + key,
                                shape=list(value.shape), dtype=str(value.dtype), status="loaded"))
        encoder.norm.load_state_dict(norm_state, strict=True)
        for key, value in norm_state.items():
            if not torch.equal(encoder.norm.state_dict()[key].cpu(), value):
                raise AssertionError("ViPT norm post-load mismatch: " + key)
    report = dict(source=str(path), sha256=digest.hexdigest(), source_net_keys=len(source),
                  depth=encoder.depth, block_indices=list(range(encoder.depth)),
                  loaded_keys=len(records), loaded_numel=sum(source[r["source"]].numel() for r in records),
                  source_numel=sum(v.numel() for v in source.values() if isinstance(v, torch.Tensor)),
                  excluded=["RGB patch embedding", "original HSI prompt", "tracking head",
                            "classification position embedding"], mappings=records)
    if report_path is not None:
        output = Path(report_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
    return report
