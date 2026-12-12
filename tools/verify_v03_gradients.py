"""One real HSI four-search v0.3 gradient/update audit via inherited Actor."""
import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import torch

from lib.config.sst_samtrack.config import cfg, update_config_from_file
from lib.train.admin.settings import Settings
from lib.train.actors.sst_samtrack import SSTSAMTrackActor
from lib.train.base_functions import update_settings, build_dataloaders, get_optimizer_scheduler
from lib.utils.box_ops import giou_loss
from lib.utils.focal_loss import FocalLoss
from sst_samtrack_v03.config import model_config_from_cfg
from sst_samtrack_v03.model import SSTSAMTrackV03
from sst_samtrack_v03.pretrained import load_aqatrack


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("v0.3 GPU gradient audit requires actual CUDA access")
    update_config_from_file(args.config)
    if not cfg.MODEL.V03.ENABLED or cfg.DATA.SEARCH.NUMBER != 4 or cfg.DATA.TEMPLATE.NUMBER != 1:
        raise ValueError("requires v0.3 and one template plus four searches")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    os.environ["SST_HOT2020_TRAIN"] = str(Path(args.data_root).resolve(strict=True))
    settings = Settings()
    settings.script_name = "sst_samtrack"
    settings.local_rank = -1
    settings.use_gpu = True
    settings.move_data_to_gpu = True
    update_settings(settings, cfg)
    loader, _ = build_dataloaders(cfg, settings)
    model = SSTSAMTrackV03(model_config_from_cfg(cfg), cfg)
    source = os.environ.get("AQATRACK_CHECKPOINT") or cfg.MODEL.PRETRAIN.AQATRACK_PATH
    transfer = load_aqatrack(model, source, output / "aqatrack_mapping.json")
    model.cuda().train()
    objective = {"giou": giou_loss, "l1": torch.nn.functional.l1_loss, "focal": FocalLoss()}
    weights = {"giou": cfg.TRAIN.GIOU_WEIGHT, "l1": cfg.TRAIN.L1_WEIGHT, "focal": 1.0}
    actor = SSTSAMTrackActor(model, objective, weights, settings, cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        optimizer, _ = get_optimizer_scheduler(model, cfg)
    modules = {"tcsa": getattr(model, "tcsa", None),
               "bssi": getattr(model, "prompts", None),
               "sam_injection": getattr(model, "sam_injection", None),
               "sctm_query": getattr(model, "query_temporal", None),
               "head": model.head}
    probes = {name: next((p for p in module.parameters() if p.requires_grad), None)
              for name, module in modules.items() if module is not None}
    before = {name: p.detach().clone() for name, p in probes.items() if p is not None}
    frozen_hivit = next(model.hivit.parameters()).detach().clone()
    frozen_sam = (next(model.sam_prior.parameters()).detach().clone()
                  if hasattr(model, "sam_prior") else None)
    data = next(iter(loader)).to("cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss, stats = actor(data)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite real-batch loss")
    loss.backward()
    gradients = {}
    for name, module in modules.items():
        if module is None:
            continue
        grads = [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError("missing/nonfinite gradient: " + name)
        norm = sum(float(g.norm().item()) for g in grads)
        if norm <= 0:
            raise RuntimeError("zero gradient: " + name)
        gradients[name] = norm
    required_paths = {
        "group_projection": model.tcsa.group_queries,
        "group_center": model.tcsa.group_center_logits,
        "group_center_shift": model.tcsa.center_shift.weight,
        "native_3d_patch": model.tcsa.native.patch.weight,
        "sam_input_projection": model.tcsa.sam_queries,
        "reverse_spectral_prompt": model.prompts[str(model.config.prompt_blocks[0])].rho,
        "query_anchor": model.query_temporal.encoder.learned,
    } if hasattr(model, "sam_prior") and hasattr(model, "query_temporal") else {}
    path_gradients = {}
    for name, parameter in required_paths.items():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError("missing/nonfinite gradient path: " + name)
        path_gradients[name] = float(parameter.grad.norm().item())
        if path_gradients[name] <= 0:
            raise RuntimeError("zero gradient path: " + name)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.GRAD_CLIP_NORM)
    optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    changes = {name: float((p.detach() - before[name]).abs().sum().item())
               for name, p in probes.items() if p is not None}
    if not all(change > 0 for change in changes.values()):
        raise RuntimeError("core module did not update: " + str(changes))
    if not torch.equal(frozen_hivit, next(model.hivit.parameters()).detach()):
        raise RuntimeError("frozen HiViT parameter changed")
    if frozen_sam is not None and not torch.equal(frozen_sam, next(model.sam_prior.parameters()).detach()):
        raise RuntimeError("frozen SAM parameter changed")
    report = {"status":"PASS", "python":sys.executable, "torch":torch.__version__,
              "cuda_runtime":torch.version.cuda, "gpu":torch.cuda.get_device_name(0),
              "physical_gpu":os.environ.get("CUDA_VISIBLE_DEVICES"),
              "config":args.config, "sample_count":int(data["template_images"].shape[1]),
              "search_count":int(data["search_images"].shape[0]),
              "loss":float(loss.detach()), "stats":stats,
              "gradient_norm_sums":gradients, "path_gradient_norms":path_gradients,
              "parameter_change_l1":changes,
              "frozen_hivit_unchanged":True,"frozen_sam_unchanged":True,
              "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
              "step_seconds":elapsed,"aqatrack_loaded_keys":transfer["loaded_keys"]}
    (output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
