"""Measure v0.3 spectral group use on one inherited, processed real sample.

The legacy checkpoint is evaluated with its original projection equation;
the current checkpoint includes the smooth valid-band center initialization.
No optimizer, GPU training process, or checkpoint is modified.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from lib.config.sst_samtrack.config import cfg, update_config_from_file
from lib.train.admin.settings import Settings
from lib.train.base_functions import build_dataloaders, update_settings
from lib.utils.box_ops import box_xywh_to_xyxy
from sst_samtrack_v03.spectral import TCSA


def checkpoint_tcsa(path, groups, c_max, spectral_dim):
    path = Path(path).resolve(strict=True)
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    digest = sha.hexdigest()
    saved = torch.load(path, map_location="cpu", weights_only=False)
    state = {key.removeprefix("tcsa."): value for key, value in saved["net"].items()
             if key.startswith("tcsa.")}
    module = TCSA(c_max=c_max, groups=groups, spectral_dim=spectral_dim)
    missing, unexpected = module.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"unexpected TCSA checkpoint keys: {unexpected}")
    legacy = "group_center_logits" not in state
    if legacy and set(missing) != {"group_center_logits", "sam_center_logits",
                                  "center_shift.weight", "center_shift.bias"}:
        raise ValueError(f"unexpected legacy missing keys: {missing}")
    if not legacy and missing:
        raise ValueError(f"current TCSA checkpoint missing keys: {missing}")
    return module.eval(), legacy, str(path), digest


def legacy_weights(module, image, box, band_valid):
    # Original v0.3 equation before the valid-band smooth-center adjustment.
    state = module.encode_template(image, box, band_valid)
    q = state.query
    b, c = image.shape[:2]
    logits = torch.einsum(
        "bkd,cd->bkc",
        module.group_queries.reshape(1, -1, q.shape[-1]) + q[:, None],
        module.band_embed,
    ).reshape(b, module.groups, 3, c) / q.shape[-1] ** .5
    return logits.masked_fill(~band_valid[:, None, None],
                              torch.finfo(logits.dtype).min).softmax(-1)


def metrics(weights, band_valid):
    weights = weights[0, :, :, band_valid[0]].float()
    groups, channels, bands = weights.shape
    flat = weights.reshape(groups, -1)
    cosine = F.cosine_similarity(flat[:, None], flat[None], dim=-1)
    positions = torch.linspace(0, 1, bands)
    centers = (weights * positions[None, None]).sum(-1)
    entropy = -(weights * weights.clamp_min(1e-12).log()).sum(-1) / torch.log(torch.tensor(float(bands)))
    return {"valid_bands": bands, "group_count": groups, "group_pair_cosine":
            cosine[torch.triu_indices(groups, groups, 1).unbind()].tolist(),
            "channel_centers_normalized": centers.tolist(),
            "channel_entropy_normalized": entropy.tolist(),
            "weights": weights.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--legacy-checkpoint", required=True)
    parser.add_argument("--current-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    update_config_from_file(args.config)
    cfg.TRAIN.BATCH_SIZE = 1
    cfg.TRAIN.NUM_WORKER = 0
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = 1
    cfg.DATA.VAL.SAMPLE_PER_EPOCH = 1
    train_root = Path(args.data_root).resolve(strict=True)
    val_root = train_root.parent / "val"
    if not val_root.is_dir():
        raise FileNotFoundError("a distinct sibling val split is required: " + str(val_root))
    os.environ["SST_HOT2020_TRAIN"] = str(train_root)
    os.environ["SST_HOT2020_VAL"] = str(val_root)
    torch.manual_seed(17)
    settings = Settings()
    settings.script_name = "sst_samtrack"
    settings.local_rank = -1
    settings.use_gpu = False
    settings.move_data_to_gpu = False
    update_settings(settings, cfg)
    train_loader, _ = build_dataloaders(cfg, settings)
    batch = next(iter(train_loader))
    image = batch["template_images"][0]
    box = box_xywh_to_xyxy(batch["template_anno"][0])
    channels = image.shape[1]
    image = F.pad(image, (0, 0, 0, 0, 0, cfg.MODEL.V03.C_MAX - channels))
    band_valid = (torch.arange(cfg.MODEL.V03.C_MAX)[None] < channels)
    reports = {}
    with torch.no_grad():
        for label, source in (("legacy", args.legacy_checkpoint),
                              ("current", args.current_checkpoint)):
            module, legacy, path, digest = checkpoint_tcsa(
                source, cfg.MODEL.V03.GROUP_COUNT, cfg.MODEL.V03.C_MAX,
                cfg.MODEL.V03.SPECTRAL_DIM)
            weights = (legacy_weights(module, image, box, band_valid) if legacy
                       else module.encode_template(image, box, band_valid).group_weights)
            reports[label] = {"path": path, "sha256": digest,
                              "projection_equation": "legacy" if legacy else "smooth_center",
                              **metrics(weights, band_valid)}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps({label: {key: value for key, value in report.items()
                              if key != "weights"} for label, report in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
