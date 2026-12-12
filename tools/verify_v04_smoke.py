"""Versioned v0.4 shape and gradient smoke test on an explicitly selected CUDA GPU."""
import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from sst_samtrack_v04.config import model_config_from_cfg
from sst_samtrack_v04.model import SSTSAMTrackV04
from sst_samtrack_v03.pretrained import load_aqatrack
from sst_samtrack_v04.spectral_vit import load_vipt_blocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--searches", type=int, default=1)
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--load-pretrained", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("v0.4 CUDA smoke requested, but CUDA is unavailable")
    torch.set_num_threads(2)
    cfg = deepcopy(base_cfg)
    update_config_from_file(args.config, base_cfg=cfg)
    if not cfg.MODEL.V04.ENABLED:
        raise ValueError("smoke config must enable v0.4")
    model = SSTSAMTrackV04(model_config_from_cfg(cfg), cfg, initialize_pretrained=True)
    if args.load_pretrained:
        load_aqatrack(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
        load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    model = model.cuda()
    model.train(args.backward)
    batch, slots, bands = args.batch, args.searches, 25
    template = torch.rand(batch, bands, 128, 128, device="cuda")
    searches = torch.rand(batch, slots, bands, 256, 256, device="cuda")
    mask = torch.arange(bands, device="cuda")[None] < 16
    mask = mask.expand(batch, -1)
    template[:, 16:] = 0
    searches[:, :, 16:] = 0
    box = torch.tensor([[.25, .25, .75, .75]], device="cuda").expand(batch, -1)
    domain = torch.ones(batch, device="cuda", dtype=torch.long)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    outputs = model(template, searches, box, mask, domain)
    if args.backward:
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
        frozen_before = model.hivit.backbone.pos_embed_x.detach().clone()
        trainable_before = model.head.predictor.conv5_ctr.weight.detach().clone()
        loss = sum(part["pred_boxes"].float().mean() + part["score_map"].float().mean()
                   for part in outputs)
        loss.backward()
        optimizer.step()
        frozen_unchanged = torch.equal(frozen_before, model.hivit.backbone.pos_embed_x)
        head_updated = not torch.equal(trainable_before, model.head.predictor.conv5_ctr.weight)
    else:
        frozen_unchanged = head_updated = None
    torch.cuda.synchronize()
    gradients = {name: any(p.grad is not None and torch.isfinite(p.grad).all().item()
                           for p in module.parameters() if p.requires_grad)
                 for name, module in (("tcsa", model.tcsa), ("prompts", model.prompts),
                                      ("spectral_vit_map", model.spectral_vit.input_map),
                                      ("query_temporal", model.query_temporal),
                                      ("head", model.head))} if args.backward else {}
    print(json.dumps({"python": sys.executable, "torch": torch.__version__,
                      "cuda": torch.version.cuda, "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                      "gpu": torch.cuda.get_device_name(0), "batch": batch, "searches": slots,
                      "elapsed_s": time.monotonic() - start,
                      "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                      "output_shapes": [{k: list(v.shape) for k, v in part.items()} for part in outputs],
                      "finite": all(torch.isfinite(v).all().item() for part in outputs for v in part.values()),
                      "gradients": gradients, "frozen_unchanged": frozen_unchanged,
                      "head_updated": head_updated, "pretrained_loaded": args.load_pretrained}))


if __name__ == "__main__":
    main()
