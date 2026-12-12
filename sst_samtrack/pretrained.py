"""Audited, module-scoped checkpoint transfer for SST-SAMTrack.

SAM2 image encoder loading remains in SAM2StageEncoder.  The two tracking
checkpoints may initialize only the inherited CenterPredictor tail.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_config_from_resume(checkpoint_path: str | Path, config):
    """Read the saved architecture without accessing any base pretrained file."""
    from sst_samtrack.model import ModelConfig

    path = Path(checkpoint_path)
    sidecar = Path(str(path) + ".sha256")
    if not sidecar.is_file():
        raise FileNotFoundError(f"SST-SAMTrack checkpoint hash is missing: {sidecar}")
    if sha256_file(path) != sidecar.read_text().strip():
        raise ValueError(f"SST-SAMTrack checkpoint hash mismatch: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("net_type") != "SSTSAMTrack":
        raise ValueError("resume checkpoint is not a full SST-SAMTrack checkpoint")
    metadata = checkpoint.get("sst_samtrack") or {}
    if "model_config" not in metadata:
        raise ValueError("resume checkpoint lacks model configuration")
    model_config = ModelConfig(**metadata["model_config"])
    if model_config.variant != config.MODEL.SST.VARIANT:
        raise ValueError("resume checkpoint variant differs from training YAML")
    return model_config


def _state(checkpoint):
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must be a dictionary")
    for field in ("net", "model", "state_dict"):
        if field in checkpoint and isinstance(checkpoint[field], dict):
            return field, checkpoint[field]
    if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        return "<root>", checkpoint
    raise ValueError("checkpoint has no tensor state dictionary")


def transfer_center_tail(model, source: str, path: str | Path,
                         claimed_targets: set[str] | None = None) -> dict:
    """Load conv2..conv5 of an identical CenterPredictor without overwriting.

    conv1 and its BatchNorm depend on the source backbone's feature basis and
    are deliberately excluded even where a bias or BN tensor has equal shape.
    """
    if source not in {"aqatrack", "vipt"}:
        raise ValueError(f"unsupported source: {source}")
    path = Path(path).expanduser().resolve(strict=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    field, state = _state(checkpoint)
    destination = model.state_dict()
    parameter_names = {name for name, _ in model.named_parameters()}
    claimed = claimed_targets if claimed_targets is not None else set()
    rows = []
    loaded_elements = 0
    loaded_keys = 0
    loaded_parameter_elements = 0
    loaded_parameter_keys = 0
    eligible_keys = 0
    for original_name, value in state.items():
        source_name = original_name.removeprefix("module.")
        target_name = None
        target = None
        if source_name.startswith("box_head."):
            suffix = source_name[len("box_head."):]
            target_name = "head.predictor." + suffix
            target = destination.get(target_name)
            if suffix.startswith("conv1_"):
                reason = "input feature basis differs; conv1 and its BatchNorm are inseparable"
            elif target is None:
                reason = "target CenterPredictor has no corresponding tensor"
            elif not suffix.startswith(("conv2_", "conv3_", "conv4_", "conv5_")):
                reason = "outside audited CenterPredictor tail"
            else:
                eligible_keys += 1
                if target_name in claimed:
                    reason = "target already initialized by an earlier source"
                elif not isinstance(value, torch.Tensor):
                    reason = "source entry is not a tensor"
                elif tuple(value.shape) != tuple(target.shape):
                    reason = "shape mismatch"
                elif value.dtype != target.dtype:
                    reason = "dtype mismatch"
                else:
                    with torch.no_grad():
                        target.copy_(value)
                    if not torch.equal(destination[target_name].cpu(), value.cpu()):
                        raise RuntimeError(f"parameter verification failed: {target_name}")
                    claimed.add(target_name)
                    loaded_keys += 1
                    loaded_elements += value.numel()
                    if target_name in parameter_names:
                        loaded_parameter_keys += 1
                        loaded_parameter_elements += value.numel()
                    reason = "loaded and value verified"
        elif source_name.startswith("backbone."):
            reason = "source ViT/HiViT backbone is not SAM2 Hiera"
        elif "prompt" in source_name or "adapter" in source_name:
            reason = "no structurally identical TCSA/BSSI module"
        else:
            reason = "no inherited module with matching structure and role"
        rows.append({
            "source": original_name, "target": target_name,
            "source_shape": list(value.shape) if isinstance(value, torch.Tensor) else None,
            "target_shape": list(target.shape) if isinstance(target, torch.Tensor) else None,
            "source_dtype": str(value.dtype) if isinstance(value, torch.Tensor) else None,
            "target_dtype": str(target.dtype) if isinstance(target, torch.Tensor) else None,
            "status": "LOADED" if reason == "loaded and value verified" else "REJECTED",
            "reason": reason,
        })
    return {
        "source": source, "path": str(path), "bytes": path.stat().st_size,
        "sha256": sha256_file(path), "top_level_keys": list(checkpoint),
        "state_field": field, "source_keys": len(state), "eligible_keys": eligible_keys,
        "loaded_keys": loaded_keys, "loaded_elements": loaded_elements,
        "loaded_parameter_keys": loaded_parameter_keys,
        "loaded_parameter_elements": loaded_parameter_elements,
        "loaded_buffer_keys": loaded_keys - loaded_parameter_keys,
        "eligible_key_coverage": loaded_keys / eligible_keys if eligible_keys else 0.0,
        "center_head_target_keys": sum(k.startswith("head.predictor.") for k in destination),
        "center_head_key_coverage": loaded_keys / sum(k.startswith("head.predictor.") for k in destination),
        "center_head_element_coverage": loaded_elements / sum(v.numel() for k, v in destination.items()
                                                     if k.startswith("head.predictor.")),
        "status": "PASS" if loaded_keys else "NO_EFFECTIVE_TRANSFER",
        "mapping": rows,
    }


def parameter_counts(model) -> dict:
    modules = {}
    for name, param in model.named_parameters():
        group = name.split(".", 1)[0]
        counts = modules.setdefault(group, {"total": 0, "trainable": 0, "frozen": 0})
        counts["total"] += param.numel()
        counts["trainable" if param.requires_grad else "frozen"] += param.numel()
    return modules


def audit_sam2_image_load(model, path: str | Path) -> dict:
    """Verify actual trunk/FPN values and document rejected SAM2 components."""
    path = Path(path).expanduser().resolve(strict=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    field, state = _state(checkpoint)
    destination = model.state_dict()
    parameter_names = {name for name, _ in model.named_parameters()}
    rows = []
    loaded = 0
    elements = 0
    parameter_elements = 0
    parameter_keys = 0
    for source_name, value in state.items():
        target_name = None
        if source_name.startswith("image_encoder.trunk."):
            target_name = "backbone.trunk." + source_name[len("image_encoder.trunk."):]
        elif source_name.startswith("image_encoder.neck."):
            target_name = "backbone.neck." + source_name[len("image_encoder.neck."):]
        target = destination.get(target_name) if target_name else None
        if target_name is None:
            reason = "outside SAM2 Hiera/FPN; memory and mask modules lack audited semantic equivalence"
        elif target is None:
            reason = "no target Hiera/FPN tensor"
        elif tuple(value.shape) != tuple(target.shape):
            reason = "shape mismatch"
        elif not torch.equal(value.cpu(), target.cpu()):
            reason = "post-load values differ"
        else:
            reason = "loaded and value verified"
            loaded += 1
            elements += value.numel()
            if target_name in parameter_names:
                parameter_keys += 1
                parameter_elements += value.numel()
        rows.append({"source": source_name, "target": target_name,
                     "source_shape": list(value.shape),
                     "target_shape": list(target.shape) if target is not None else None,
                     "source_dtype": str(value.dtype),
                     "target_dtype": str(target.dtype) if target is not None else None,
                     "status": "LOADED" if reason == "loaded and value verified" else "REJECTED",
                     "reason": reason})
    expected = len(model.backbone.trunk.state_dict()) + len(model.backbone.neck.state_dict())
    if loaded != expected:
        raise RuntimeError(f"SAM2 post-load verification {loaded}/{expected}")
    return {"source": "sam2", "path": str(path), "bytes": path.stat().st_size,
            "sha256": model.backbone.load_report["sha256"],
            "top_level_keys": list(checkpoint), "state_field": field,
            "source_keys": len(state), "loaded_keys": loaded,
            "loaded_elements": elements, "target_keys": expected,
            "loaded_parameter_keys": parameter_keys,
            "loaded_parameter_elements": parameter_elements,
            "loaded_buffer_keys": loaded - parameter_keys,
            "target_coverage": loaded / expected,
            "module_coverage": {
                "hiera_trunk": sum(r["status"] == "LOADED" and r["target"].startswith("backbone.trunk.")
                                   for r in rows) / len(model.backbone.trunk.state_dict()),
                "fpn_neck": sum(r["status"] == "LOADED" and r["target"].startswith("backbone.neck.")
                                for r in rows) / len(model.backbone.neck.state_dict()),
            },
            "status": "PASS", "mapping": rows}


def load_from_cfg(model, pretrain_cfg, *, audit_sam2: bool = False) -> dict:
    """Initialize enabled sources once, before optimizer construction."""
    import os
    if pretrain_cfg.SAM2_TEMPORAL:
        raise ValueError("SAM2 memory attention is not semantically compatible with SCTM; temporal transfer unavailable")
    report = {"sources": {}, "policy": "SAM2 Hiera/FPN, then AQATrack CenterPredictor tail, then ViPT tail without overwrite"}
    if pretrain_cfg.SAM2_ENABLED:
        if model.backbone.load_report is None:
            raise RuntimeError("SAM2 was enabled but no Hiera/FPN parameters were loaded")
        report["sources"]["sam2"] = (audit_sam2_image_load(model, model.config.checkpoint)
                                       if audit_sam2 else model.backbone.load_report)
    claimed = set()
    for name in ("aqatrack", "vipt"):
        prefix = name.upper()
        if not getattr(pretrain_cfg, prefix + "_ENABLED"):
            continue
        if getattr(pretrain_cfg, prefix + "_SCOPE") != "center_tail":
            raise ValueError(f"unsupported {name} transfer scope")
        path = os.environ.get(prefix + "_CHECKPOINT") or getattr(pretrain_cfg, prefix + "_PATH")
        if not path:
            raise ValueError(f"{prefix}_CHECKPOINT or MODEL.PRETRAIN.{prefix}_PATH required")
        result = transfer_center_tail(model, name, path, claimed)
        report["sources"][name] = result
        if result["loaded_keys"] == 0:
            raise RuntimeError(f"{name} enabled but transferred no effective parameters")
    report["parameter_counts"] = parameter_counts(model)
    random_modules = [
        "spectral", "backbone.interactions", "backbone.spectral_merge",
        "backbone.fusion", "match", "box_tokens", "temporal",
    ]
    if not pretrain_cfg.SAM2_ENABLED:
        random_modules += ["backbone.trunk", "backbone.neck"]
    random_modules.append("head.predictor.conv1_*" if claimed else "head.predictor")
    report["randomly_initialized_modules"] = random_modules
    model.pretrain_report = report
    return report
