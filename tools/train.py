import argparse
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sst_samtrack import SSTSAMTrack
from sst_samtrack.config import load_config
from sst_samtrack.data import discover_sequences, OracleClipDataset
from sst_samtrack.head import center_loss


def run(args):
    cfg, data, train = load_config(args.config)
    if not cfg.checkpoint and not args.allow_random_backbone:
        raise ValueError("pretrained SAM2.1 checkpoint required; use --allow-random-backbone only for development")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    seed = int(train.get("seed", 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    seqs = discover_sequences(args.data_root, data["bands"], data.get("mosaic_cell"), data["scale"],
                              annotation_scale=data.get("annotation_scale", 1.0))
    manifest = [(s.name, len(s.frames), s.bands) for s in seqs]
    split_hash = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
    dataset = OracleClipDataset(seqs, cfg.c_max, data["clip_length"], data["template_size"],
                                data["search_size"], data["crop_factor"])
    if args.samples:
        dataset = Subset(dataset, list(range(min(args.samples, len(dataset)))))
    if args.overfit:
        dataset = Subset(dataset, [0])
    loader = DataLoader(dataset, batch_size=train.get("batch_size", 1), shuffle=not args.overfit, num_workers=0)
    device = torch.device(args.device)
    model = SSTSAMTrack(cfg).to(device).train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=train.get("learning_rate", 1e-4), weight_decay=train.get("weight_decay", 1e-4))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)
    start = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu")
        if saved["split_hash"] != split_hash or saved["config"] != asdict(cfg):
            raise ValueError("resume configuration or data split changed")
        if saved.get("planned_steps") is not None and saved["planned_steps"] != args.steps:
            raise ValueError("resume total planned steps changed; scheduler state would be inconsistent")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start = saved["step"]
        torch.set_rng_state(saved["rng_state"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    iterator = iter(loader)
    with (output / "train.jsonl").open("a") as log:
        for step in range(start, args.steps):
            try: batch = next(iterator)
            except StopIteration:
                iterator = iter(loader); batch = next(iterator)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            results = model.forward_clip(batch["template"], batch["searches"], batch["template_box"],
                                         batch["band_mask"], batch["domain"], batch["frame_ids"])
            losses = [center_loss(result, batch["targets"][:, t])[0] for t, result in enumerate(results)]
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at step {step}")
            loss.backward()
            def grad_norm(parameters):
                values = [p.grad.detach().float().norm() ** 2 for p in parameters if p.grad is not None]
                return float(torch.stack(values).sum().sqrt()) if values else 0.0
            gradients = dict(tcsa=grad_norm(model.spectral.parameters()),
                             bssi=grad_norm(model.backbone.interactions.parameters()),
                             sctm=grad_norm(model.temporal.parameters()),
                             frozen_backbone=grad_norm(model.backbone.trunk.parameters()))
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 10)
            optimizer.step(); scheduler.step()
            record = {"step": step + 1, "loss": float(loss.detach()), "samples": len(dataset),
                      "device": str(device), "oracle_crop": True, "grad_norm": gradients}
            if device.type == "cuda": record["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
            log.write(json.dumps(record) + "\n"); log.flush()
            print(json.dumps(record), flush=True)
            if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
                path = output / f"step_{step + 1:06d}.pt"
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                scheduler=scheduler.state_dict(), step=step + 1, seed=seed,
                                planned_steps=args.steps,
                                rng_state=torch.get_rng_state(), config=asdict(cfg), split_hash=split_hash,
                                sam2_load_report=model.backbone.load_report), path)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                path.with_suffix(".sha256").write_text(digest + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/base_plus.yaml")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--output", default="output/train")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--resume")
    parser.add_argument("--allow-random-backbone", action="store_true")
    run(parser.parse_args())
