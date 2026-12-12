"""Explicit, fail-fast AQATrack transfer for the inherited tracking modules."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


def load_aqatrack(model, path, report_path=None):
    """Load only the semantically identical HiViT and CenterPredictor.

    The caller constructs the optimizer *after* this function. A full v0.3
    resume/evaluation must instead strictly restore its own model state.
    """
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    # This is the locally audited, public AQATrack checkpoint. PyTorch's
    # weights_only reader cannot decode its training-settings object.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "net" not in checkpoint or not isinstance(checkpoint["net"], dict):
        raise ValueError("AQATrack checkpoint has no tensor 'net' state")
    source = checkpoint["net"]
    mappings = []
    for prefix, target in (("backbone.", model.hivit.backbone),
                           ("box_head.", model.head.predictor)):
        own = target.state_dict()
        part = {}
        for key, value in own.items():
            source_key = prefix + key
            src = source.get(source_key)
            if not isinstance(src, torch.Tensor) or src.shape != value.shape or src.dtype != value.dtype:
                raise ValueError(f"AQATrack core parameter mismatch: {source_key}: "
                                 f"{None if src is None else tuple(src.shape)} vs {tuple(value.shape)}")
            part[key] = src
            mappings.append(dict(source=source_key, target=("hivit.backbone." if prefix == "backbone." else "head.predictor.") + key,
                                 shape=list(value.shape), dtype=str(value.dtype), status="loaded"))
        target.load_state_dict(part, strict=True)
        loaded = target.state_dict()
        for key, value in part.items():
            if not torch.equal(loaded[key].cpu(), value):
                raise AssertionError("post-load value mismatch: " + prefix + key)
    report = dict(path=str(path), sha256=digest.hexdigest(),
                  source_net_keys=len(source), loaded_keys=len(mappings),
                  loaded_numel=sum(source[item["source"]].numel() for item in mappings),
                  hivit_keys=len(model.hivit.backbone.state_dict()),
                  head_keys=len(model.head.predictor.state_dict()), mappings=mappings)
    if report_path is not None:
        output = Path(report_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
    return report
