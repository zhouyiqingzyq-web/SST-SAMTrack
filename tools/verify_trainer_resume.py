"""One real HOT2020 sample through inherited LTRTrainer, then strict resume.

This CPU diagnostic deliberately performs only one optimizer update. It does
not stand in for the required GPU pilot or overfit experiment.
"""
import argparse
import contextlib
import io
import os
from pathlib import Path

import torch

from lib.config.sst_samtrack.config import cfg, update_config_from_file, model_config_from_cfg
from lib.train.admin.settings import Settings
from lib.train.actors.sst_samtrack import SSTSAMTrackActor
from lib.train.base_functions import update_settings, build_dataloaders, get_optimizer_scheduler
from lib.train.trainers import LTRTrainer
from lib.utils.box_ops import giou_loss
from lib.utils.focal_loss import FocalLoss
from sst_samtrack.model import SSTSAMTrack
from sst_samtrack.pretrained import load_from_cfg, model_config_from_resume


def build_trainer(output, resume=False, device="cpu", project_name="resume_probe",
                  config_name="base_plus", resume_checkpoint=None):
    is_v03 = bool(cfg.MODEL.V03.ENABLED)
    is_v04 = bool(cfg.MODEL.V04.ENABLED)
    if is_v03 and is_v04:
        raise ValueError("v0.3 and v0.4 cannot be enabled together")
    checkpoint_type = ("SSTSAMTrackV04" if is_v04 else
                       "SSTSAMTrackV03" if is_v03 else "SSTSAMTrack")
    saved = (Path(resume_checkpoint) if resume_checkpoint is not None else
             output / "checkpoints" / "train/sst_samtrack" / project_name /
             (checkpoint_type + "_ep0001.pth.tar"))
    if is_v04:
        from sst_samtrack_v04.model import SSTSAMTrackV04
        from sst_samtrack_v04.config import (model_config_from_cfg as v04_from_cfg,
                                             model_config_from_checkpoint)
        from sst_samtrack_v03.pretrained import load_aqatrack
        from sst_samtrack_v04.spectral_vit import load_vipt_blocks
        model_config = (model_config_from_checkpoint(torch.load(saved, map_location="cpu", weights_only=False))
                        if resume else v04_from_cfg(cfg))
        net = SSTSAMTrackV04(model_config, cfg, initialize_pretrained=not resume)
        if not resume:
            aq = load_aqatrack(net, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
            vi = load_vipt_blocks(net.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
            net.pretrain_report = {"aqatrack": aq, "vipt": vi, "sam2": net.sam_prior.load_report}
    elif is_v03:
        from sst_samtrack_v03.model import SSTSAMTrackV03
        from sst_samtrack_v03.config import (model_config_from_cfg as v03_from_cfg,
                                              model_config_from_checkpoint)
        from sst_samtrack_v03.pretrained import load_aqatrack
        model_config = (model_config_from_checkpoint(torch.load(saved, map_location="cpu", weights_only=False))
                        if resume else v03_from_cfg(cfg))
        net = SSTSAMTrackV03(model_config, cfg, initialize_pretrained=not resume)
        if not resume:
            source = os.environ.get("AQATRACK_CHECKPOINT") or cfg.MODEL.PRETRAIN.AQATRACK_PATH
            net.pretrain_report = load_aqatrack(net, source)
    else:
        model_config = (model_config_from_resume(saved, cfg) if resume
                        else model_config_from_cfg(cfg))
        net = SSTSAMTrack(model_config, initialize_pretrained=not resume)
        if not resume:
            load_from_cfg(net, cfg.MODEL.PRETRAIN)
    objective = {"giou": giou_loss, "l1": torch.nn.functional.l1_loss, "focal": FocalLoss()}
    weights = {"giou": cfg.TRAIN.GIOU_WEIGHT, "l1": cfg.TRAIN.L1_WEIGHT, "focal": 1.0}
    settings = Settings()
    settings.script_name = "sst_samtrack"
    settings.config_name = config_name
    settings.project_path = "train/sst_samtrack/" + project_name
    settings.save_dir = str(output)
    settings.env.workspace_dir = str(output)
    settings.env.tensorboard_dir = str(output / "tensorboard")
    settings.local_rank = -1
    settings.use_gpu = device.startswith("cuda")
    settings.device = torch.device(device)
    settings.use_wandb = False
    settings.move_data_to_gpu = device.startswith("cuda")
    settings.save_every_epoch = True
    settings.seed = 42
    settings.log_file = str(output / "train.log")
    update_settings(settings, cfg)
    loader, _ = build_dataloaders(cfg, settings)
    actor = SSTSAMTrackActor(net, objective, weights, settings, cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        optimizer, scheduler = get_optimizer_scheduler(net, cfg)
    return LTRTrainer(actor, [loader], optimizer, settings, scheduler, use_amp=cfg.TRAIN.AMP)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--bands", type=int, choices=(15, 16, 25), default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    data_env = {15: "SST_HSI15_TRAIN", 16: "SST_HOT2020_TRAIN", 25: "SST_IMEC25_TRAIN"}
    os.environ[data_env[args.bands]] = args.data_root
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no usable GPU is visible")
    if args.device == "cpu":
        print("CUDA unavailable; running a CPU trainer checkpoint diagnostic")
    update_config_from_file(args.config)
    if args.bands == 25:
        cfg.DATA.TRAIN.DATASETS_NAME = ["IMEC25"]
        cfg.DATA.VAL.DATASETS_NAME = ["IMEC25"]
        cfg.DATA.NATIVE_SCALE = 255.0
        cfg.DATA.ANNOTATION_SCALE = 5.0
    elif args.bands == 15:
        cfg.DATA.TRAIN.DATASETS_NAME = ["HSI15"]
        cfg.DATA.VAL.DATASETS_NAME = ["HSI15"]
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = args.batch_size
    cfg.DATA.VAL.SAMPLE_PER_EPOCH = args.batch_size
    cfg.TRAIN.BATCH_SIZE = args.batch_size
    cfg.TRAIN.NUM_WORKER = 0
    cfg.TRAIN.PRINT_INTERVAL = 1
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    trainer = build_trainer(output, device=args.device)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    trainer.train(1, load_latest=False, fail_safe=False)
    if args.device == "cuda":
        print("CUDA peak allocated bytes:", torch.cuda.max_memory_allocated())
    assert trainer.global_step == 1 and trainer.epoch == 1
    net = trainer.actor.net
    if args.device == "cuda":
        assert all(p.device.type == "cuda" for p in net.parameters())
        assert all(p.device.type == "cuda" for group in trainer.optimizer.param_groups
                   for p in group["params"])
        assert all(state[key].device.type == "cuda"
                   for state in trainer.optimizer.state.values()
                   for key in ("exp_avg", "exp_avg_sq") if key in state)
    grad_norms = {}
    for name, module in (("TCSA", net.spectral), ("BSSI", net.backbone.interactions),
                         ("SCTM", net.temporal), ("CenterHead", net.head)):
        grad_norms[name] = sum(float(p.grad.norm()) for p in module.parameters()
                               if p.grad is not None)
        assert grad_norms[name] > 0, name + " received no gradient"
        assert all(torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None)
    assert all(p.grad is None for p in net.backbone.trunk.parameters())
    checkpoint = output / "checkpoints" / trainer.settings.project_path / "SSTSAMTrack_ep0001.pth.tar"
    assert checkpoint.is_file() and Path(str(checkpoint) + ".sha256").is_file()
    state = trainer.optimizer.state_dict()
    assert state["state"], "optimizer did not receive an update"
    sample_key = next(iter(state["state"]))
    moment = state["state"][sample_key]["exp_avg"].clone()
    scheduler_state = trainer.lr_scheduler.state_dict()
    del trainer
    resumed = build_trainer(output, resume=True, device=args.device)
    assert resumed.load_checkpoint(str(checkpoint))
    loaded_state = resumed.optimizer.state_dict()
    if args.device == "cuda":
        assert all(state[key].device.type == "cuda"
                   for state in resumed.optimizer.state.values()
                   for key in ("exp_avg", "exp_avg_sq") if key in state)
    assert resumed.epoch == 1 and resumed.global_step == 1
    assert resumed.lr_scheduler.state_dict() == scheduler_state
    assert torch.equal(loaded_state["state"][sample_key]["exp_avg"], moment)
    original_digest = resumed.settings.data_split_digest
    resumed.settings.data_split_digest = "different-split"
    try:
        resumed.load_checkpoint(str(checkpoint))
    except ValueError as exc:
        assert "data split changed" in str(exc)
    else:
        raise AssertionError("resume accepted a changed data split")
    resumed.settings.data_split_digest = original_digest
    print("PASS real sample LTRTrainer step, checkpoint hash, epoch/global_step, optimizer and scheduler resume")
    print("PASS changed data split rejected at resume")
    print("grad norms:", grad_norms, "frozen SAM2 trunk: no gradients")
    print("checkpoint:", checkpoint)


if __name__ == "__main__":
    main()
