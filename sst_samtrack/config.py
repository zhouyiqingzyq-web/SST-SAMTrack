import os
from pathlib import Path
import yaml
from .model import ModelConfig


def load_config(path):
    with Path(path).open() as file:
        raw = yaml.safe_load(file)
    if set(raw) - {"model", "data", "train"}:
        raise ValueError(f"unknown top-level config fields: {set(raw) - {'model', 'data', 'train'}}")
    model = dict(raw.get("model", {}))
    model["sam2_root"] = os.environ.get("SAM2_ROOT", model.get("sam2_root"))
    model["checkpoint"] = os.environ.get("SAM2_CHECKPOINT", model.get("checkpoint"))
    if not model["sam2_root"]:
        raise ValueError("SAM2_ROOT or model.sam2_root required")
    cfg = ModelConfig(**model)
    if cfg.c_max not in {15, 16, 25} and cfg.c_max < 25:
        raise ValueError("c_max must accommodate 15/16/25 bands")
    if cfg.train_mode not in {"joint_bidirectional", "parallel_causal"}:
        raise ValueError("invalid train_mode")
    if not 0 <= cfg.context_drop <= 1:
        raise ValueError("context_drop must be within [0,1]")
    if not set(cfg.bssi_stages).issubset({3, 4}):
        raise ValueError("BSSI stages must be 3 and/or 4")
    if cfg.history < 0:
        raise ValueError("history must be nonnegative")
    return cfg, raw.get("data", {}), raw.get("train", {})
