"""Versioned v0.4 model configuration and strict checkpoint reconstruction."""
from __future__ import annotations

import os

from .model import V04Config


def model_config_from_cfg(cfg):
    item = cfg.MODEL.V04
    return V04Config(
        c_max=item.C_MAX, group_count=item.GROUP_COUNT,
        spectral_dim=item.SPECTRAL_DIM, window_attn_depth=item.WINDOW_ATTN_DEPTH,
        target_aggregation=item.TARGET_AGGREGATION,
        domain_adapter=item.DOMAIN_ADAPTER, vit_depth=item.VIT_DEPTH,
        frozen_vit=item.FROZEN_VIT, frozen_hivit=item.FROZEN_HIVIT,
        prompt_blocks=tuple(item.PROMPT_BLOCKS), reverse_prompt=item.REVERSE_PROMPT,
        sam2_root=os.environ.get("SAM2_ROOT") or item.SAM2_ROOT,
        sam_variant=item.SAM_VARIANT,
        sam_checkpoint=os.environ.get("SAM2_CHECKPOINT") or item.SAM_CHECKPOINT,
        context_drop=item.CONTEXT_DROP, history=item.HISTORY,
        hivit_input_norm=item.HIVIT_INPUT_NORM,
        revision=item.REVISION,
        scfa_enabled=item.SCFA_ENABLED, scfa_type=item.SCFA_TYPE,
        scfa_inner_dim=item.SCFA_INNER_DIM,
        scfa_init_scale=item.SCFA_INIT_SCALE,
        sam_enabled=item.SAM_ENABLED)


def model_config_from_checkpoint(saved):
    if saved.get("net_type") != "SSTSAMTrackV04":
        raise ValueError("v0.4 checkpoint type mismatch")
    metadata = saved.get("sst_samtrack") or {}
    if "model_config" not in metadata or "net" not in saved:
        raise ValueError("v0.4 checkpoint lacks full model configuration/state")
    config = dict(metadata["model_config"])
    config["prompt_blocks"] = tuple(config["prompt_blocks"])
    # Historical v0.4 checkpoints did not contain SCFA parameters.
    config.setdefault("scfa_enabled", False)
    config.setdefault("scfa_type", "spectral_query")
    config.setdefault("scfa_inner_dim", 64)
    config.setdefault("scfa_init_scale", .01)
    config.setdefault("sam_enabled", True)
    return V04Config(**config)
