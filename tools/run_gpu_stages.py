"""G3/G4/G5 diagnostics through the inherited Sampler, Actor and LTRTrainer."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lib.config.sst_samtrack.config import cfg, update_config_from_file
from tools.verify_trainer_resume import build_trainer


class FixedProcessedBatchLoader:
    """Repeat one real, already processed tracking batch for an overfit check."""
    def __init__(self, original, steps):
        self.original = original
        self.steps = steps
        self.batch = next(iter(original))
        self.name = original.name
        self.training = original.training
        self.epoch_interval = original.epoch_interval
        self.stack_dim = original.stack_dim
        self.sampler = original.sampler
        self.dataset = original.dataset
        self.dataset.samples_per_epoch = steps * self.batch["template_images"].shape[self.stack_dim]

    def __iter__(self):
        for _ in range(self.steps):
            yield self.batch

    def __len__(self):
        return self.steps


def _parameter_probe(model):
    if hasattr(model, "hivit"):
        temporal_probe = (model.query_temporal.encoder.visual_query.weight
                          if getattr(model.config, "revision", "legacy") == "implicit_slot"
                          else next(model.query_temporal.parameters()))
        probes = {name: next(module.parameters()) for name, module in (
            ("tcsa", model.tcsa), ("bssi", model.prompts),
            ("sam_injection", model.sam_injection), ("head", model.head))} | {
                "sctm": temporal_probe}
        if getattr(model, "scfa", None) is not None:
            probes["scfa_q"] = model.scfa.q.weight
            probes["scfa_alpha"] = model.scfa.alpha
        return probes
    return {
        "tcsa": next(model.spectral.parameters()),
        "bssi": next(model.backbone.interactions.parameters()),
        "sctm": next(model.temporal.parameters()),
        "head": next(model.head.parameters()),
    }


def _cuda_state(optimizer):
    return all(state[key].device.type == "cuda"
               for state in optimizer.state.values()
               for key in ("exp_avg", "exp_avg_sq") if key in state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("overfit", "pilot", "resume"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU stage requested but no usable CUDA device is visible")
    update_config_from_file(args.config)
    if cfg.DATA.SEARCH.NUMBER != 4 or cfg.DATA.TEMPLATE.NUMBER != 1:
        raise ValueError("GPU gates require one template and four searches")
    if args.stage == "overfit" and (cfg.TRAIN.BATCH_SIZE != 1 or
                                    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH != 1):
        raise ValueError("overfit YAML must sample one real batch before fixing it")
    if args.stage == "pilot" and cfg.DATA.TRAIN.SAMPLE_PER_EPOCH != 200:
        raise ValueError("pilot YAML must contain exactly 200 real samples")
    if args.stage == "resume" and cfg.DATA.TRAIN.SAMPLE_PER_EPOCH != 200:
        raise ValueError("resume must use the pilot YAML")
    if not cfg.MODEL.V04.ENABLED:
        if not args.data_root:
            raise ValueError("--data-root is required for the legacy single-domain stages")
        os.environ["SST_HOT2020_TRAIN"] = str(Path(args.data_root).resolve())
    output = Path(args.output).resolve()
    project_name = Path(args.config).stem
    checkpoint_dir = output / "checkpoints" / "train" / "sst_samtrack" / project_name
    net_type = ("SSTSAMTrackV04" if cfg.MODEL.V04.ENABLED else
                "SSTSAMTrackV03" if cfg.MODEL.V03.ENABLED else "SSTSAMTrack")
    checkpoint = checkpoint_dir / (net_type + "_ep0001.pth.tar")
    if args.stage != "resume" and checkpoint.exists():
        raise FileExistsError("fresh GPU gate output already has a checkpoint: " + str(checkpoint))
    if args.stage == "resume" and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    trainer = build_trainer(output, resume=args.stage == "resume", device="cuda",
                            project_name=project_name, config_name=project_name,
                            resume_checkpoint=checkpoint if args.stage == "resume" else None)
    history = []
    original_loss = trainer.actor.compute_losses

    def observed_loss(predictions, data, return_status=True):
        result = original_loss(predictions, data, return_status)
        if return_status:
            _, status = result
            history.append(dict(status))
        return result

    trainer.actor.compute_losses = observed_loss
    model = trainer.actor.net
    resume_state = None
    if args.stage == "resume":
        if trainer.load_checkpoint(str(checkpoint)) is not True:
            raise RuntimeError("pilot checkpoint did not load")
        if trainer.epoch != 1 or trainer.global_step != 200 // cfg.TRAIN.BATCH_SIZE:
            raise RuntimeError("pilot epoch/global step were not restored")
        resume_state = {
            "epoch": trainer.epoch,
            "global_step": trainer.global_step,
            "scheduler_last_epoch": trainer.lr_scheduler.state_dict()["last_epoch"],
            "optimizer_steps": {key: int(trainer.optimizer.state[param]["step"].item())
                                for key, param in _parameter_probe(trainer.actor.net).items()},
        }
        if any(step != resume_state["global_step"]
               for step in resume_state["optimizer_steps"].values()):
            raise RuntimeError("pilot optimizer steps were not restored")
    before = {key: param.detach().cpu().clone() for key, param in _parameter_probe(model).items()}
    frozen_parameter = (next(model.hivit.parameters()) if hasattr(model, "hivit")
                        else next(model.backbone.trunk.parameters()))
    frozen = frozen_parameter.detach().cpu().clone()
    if args.stage == "overfit":
        trainer.loaders[0] = FixedProcessedBatchLoader(trainer.loaders[0], 100)
    elif args.stage == "resume":
        trainer.loaders[0].dataset.samples_per_epoch = cfg.TRAIN.BATCH_SIZE
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    trainer.train(2 if args.stage == "resume" else 1,
                  load_latest=False, fail_safe=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    expected_steps = (100 if args.stage == "overfit" else
                      1 if args.stage == "resume" else
                      200 // cfg.TRAIN.BATCH_SIZE)
    if len(history) != expected_steps:
        raise RuntimeError(f"expected {expected_steps} updates, observed {len(history)}")
    if not all(torch.isfinite(torch.tensor(list(item.values()))).all() for item in history):
        raise RuntimeError("nonfinite training status")
    updates = {key: float((param.detach().cpu() - before[key]).abs().sum())
               for key, param in _parameter_probe(model).items()}
    if not all(value > 0 for value in updates.values()):
        raise RuntimeError("one or more core modules did not update")
    if not torch.equal(frozen_parameter.detach().cpu(), frozen):
        raise RuntimeError("frozen core trunk changed")
    if not _cuda_state(trainer.optimizer):
        raise RuntimeError("AdamW moments are not on CUDA")
    gradients = {}
    modules = (("TCSA", model.tcsa), ("BSSI", model.prompts),
               ("SAMPriorInjection", model.sam_injection),
               ("SCTM", model.query_temporal), ("CenterHead", model.head)) if hasattr(model, "hivit") else (
               ("TCSA", model.spectral), ("BSSI", model.backbone.interactions),
               ("SCTM", model.temporal), ("CenterHead", model.head))
    if getattr(model, "scfa", None) is not None:
        modules += (("SCFA", model.scfa),)
    for name, module in modules:
        values = [param.grad for param in module.parameters() if param.grad is not None]
        if not values or any(not torch.isfinite(grad).all() for grad in values):
            raise RuntimeError(name + " has missing or nonfinite gradients")
        gradients[name] = sum(float(grad.float().norm()) for grad in values)
        if gradients[name] <= 0:
            raise RuntimeError(name + " has zero gradient")
    if args.stage == "resume":
        if trainer.epoch != 2 or trainer.global_step != resume_state["global_step"] + 1:
            raise RuntimeError("resumed epoch/global step did not advance by one update")
        actual_steps = {key: int(trainer.optimizer.state[param]["step"].item())
                        for key, param in _parameter_probe(model).items()}
        if any(step != trainer.global_step for step in actual_steps.values()):
            raise RuntimeError("resumed optimizer did not advance exactly one step")
        if trainer.lr_scheduler.state_dict()["last_epoch"] != resume_state["scheduler_last_epoch"] + 1:
            raise RuntimeError("resumed scheduler did not advance by one epoch")
    saved_checkpoint = checkpoint_dir / (net_type + ("_ep0002.pth.tar" if args.stage == "resume"
                                          else "_ep0001.pth.tar"))
    if not saved_checkpoint.is_file() or not Path(str(saved_checkpoint) + ".sha256").is_file():
        raise RuntimeError("Trainer did not save a checkpoint and hash sidecar")
    report = {
        "status": "EXECUTED", "stage": args.stage, "python": sys.executable,
        "python_version": sys.version, "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(), "gpu_index": torch.cuda.current_device(),
        "batch_size": cfg.TRAIN.BATCH_SIZE, "searches_per_sample": 4,
        "actual_samples": len(history) * cfg.TRAIN.BATCH_SIZE,
        "updates": len(history), "global_step": trainer.global_step,
        "elapsed_seconds": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "parameter_update_l1": updates, "last_grad_norms": gradients,
        "initial": history[0], "final": history[-1],
        "history": history, "checkpoint_dir": str(checkpoint_dir),
        "saved_checkpoint": str(saved_checkpoint),
    }
    if resume_state is not None:
        report["restored"] = resume_state
    if args.stage == "overfit":
        report["learned_location"] = (
            history[-1]["Loss/total"] < history[0]["Loss/total"] and
            history[-1]["IoU"] > history[0]["IoU"])
        report["status"] = "PASS" if report["learned_location"] else "FAIL"
    else:
        report["status"] = "PASS"
    report_path = output / (args.stage + "_gpu_report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print("GPU stage report:", report_path)
    if report["status"] != "PASS":
        raise RuntimeError("fixed real-sample overfit did not improve loss and IoU")


if __name__ == "__main__":
    main()
