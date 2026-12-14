"""AQATrack HiViT-only transfer; v0.6 head has incompatible structure."""
import hashlib
import json
from pathlib import Path

import torch


def load_aqatrack_hivit(model, path, report_path=None):
    source_path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with source_path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    saved = torch.load(source_path, map_location='cpu', weights_only=False)
    if not isinstance(saved, dict) or not isinstance(saved.get('net'), dict):
        raise ValueError('AQATrack checkpoint lacks net state')
    source = saved['net']
    target = model.hivit.backbone
    mapping = {}
    for name, value in target.state_dict().items():
        src = source.get('backbone.' + name)
        if not isinstance(src, torch.Tensor) or src.shape != value.shape or src.dtype != value.dtype:
            raise ValueError('AQATrack HiViT mismatch: ' + name)
        mapping[name] = src
    target.load_state_dict(mapping, strict=True)
    if any(not torch.equal(target.state_dict()[name].cpu(), value)
           for name, value in mapping.items()):
        raise AssertionError('AQATrack HiViT post-load mismatch')
    report = dict(path=str(source_path), sha256=digest.hexdigest(),
                  loaded_keys=len(mapping), loaded_numel=sum(x.numel() for x in mapping.values()),
                  excluded_head='v0.6 DenseCenterHead has a different architecture')
    if report_path is not None:
        Path(report_path).write_text(json.dumps(report, indent=2) + '\n')
    return report
