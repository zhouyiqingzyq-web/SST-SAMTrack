"""Translate the inherited YAML schema into the isolated v0.3 model config."""
import os
from .model import V03Config


def model_config_from_cfg(cfg):
    item = cfg.MODEL.V03
    root = os.environ.get("SAM2_ROOT") or item.SAM2_ROOT or None
    checkpoint = os.environ.get("SAM2_CHECKPOINT") or item.SAM_CHECKPOINT or None
    return V03Config(c_max=item.C_MAX, frozen_hivit=item.FROZEN_HIVIT,
                     group_count=item.GROUP_COUNT, mode=item.MODE,
                     spectral_dim=item.SPECTRAL_DIM,
                     prompt_blocks=tuple(item.PROMPT_BLOCKS),
                     sam2_root=root, sam_variant=item.SAM_VARIANT,
                     sam_checkpoint=checkpoint,
                     context_drop=item.CONTEXT_DROP, history=item.HISTORY,
                     hivit_input_norm=item.HIVIT_INPUT_NORM)


def model_config_from_checkpoint(saved):
    """Reconstruct legacy v0.3 topology from checkpoint keys, without rewriting it."""
    if saved.get("net_type") != "SSTSAMTrackV03":
        raise ValueError("v0.3 checkpoint type mismatch")
    metadata = saved.get("sst_samtrack") or {}
    if "model_config" not in metadata or "net" not in saved:
        raise ValueError("checkpoint lacks v0.3 configuration or model state")
    config = dict(metadata["model_config"])
    keys = saved["net"]
    if "projection_version" not in config:
        config["projection_version"] = (
            "smooth_centers" if "tcsa.group_center_logits" in keys else "uniform")
    if "legacy_optional_branches" not in config:
        config["legacy_optional_branches"] = (
            config["mode"] in {"V2", "V3", "V5"} and
            ("tcsa.sam_queries" in keys or any(k.startswith("tcsa.native.") for k in keys)))
    return V03Config(**config)
