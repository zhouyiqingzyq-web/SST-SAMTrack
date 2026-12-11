import argparse
import json
import time
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sst_samtrack import SSTSAMTrack
from sst_samtrack.config import load_config
from sst_samtrack.data import discover_sequences
from sst_samtrack.online import OnlineTracker


def overlap(a, b):
    ax1, ay1, aw, ah = a; bx1, by1, bw, bh = b
    ix = max(0, min(ax1 + aw, bx1 + bw) - max(ax1, bx1))
    iy = max(0, min(ay1 + ah, by1 + bh) - max(ay1, by1))
    inter = ix * iy
    return inter / max(aw * ah + bw * bh - inter, 1e-8)


def run(args):
    cfg, data, _ = load_config(args.config)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model = SSTSAMTrack(cfg)
    saved = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(saved["model"], strict=True)
    sequences = discover_sequences(args.data_root, data["bands"], data.get("mosaic_cell"), data["scale"],
                                   annotation_scale=data.get("annotation_scale", 1.0))
    if args.sequence:
        sequences = [seq for seq in sequences if seq.name == args.sequence]
        if not sequences:
            raise ValueError(f"sequence not found: {args.sequence}")
    results = []
    for seq in sequences:
        tracker = OnlineTracker(model, args.device, data["template_size"], data["search_size"], data["crop_factor"])
        tracker.initialize(seq.frame(0), seq.boxes_xywh[0].tolist(), seq.domain)
        ious, distances, elapsed = [1.0], [0.0], []
        for index in range(1, len(seq.frames)):
            image = seq.frame(index)
            if args.device.startswith("cuda"): torch.cuda.synchronize()
            t0 = time.perf_counter()
            predicted = tracker.track(image, seq.domain)["target_bbox"]
            if args.device.startswith("cuda"): torch.cuda.synchronize()
            elapsed.append(time.perf_counter() - t0)
            true = seq.boxes_xywh[index].tolist()
            ious.append(overlap(predicted, true))
            distances.append(float(np.linalg.norm(np.array(predicted[:2]) + np.array(predicted[2:]) / 2 -
                                                  np.array(true[:2]) - np.array(true[2:]) / 2)))
        thresholds = np.linspace(0, 1, 101)
        auc = float(np.mean([np.mean(np.array(ious) >= t) for t in thresholds]))
        item = dict(sequence=seq.name, frames=len(seq.frames), auc=auc,
                    dp20=float(np.mean(np.array(distances) <= 20)),
                    model_fps=float((len(elapsed) / sum(elapsed)) if elapsed else 0))
        results.append(item); print(json.dumps(item), flush=True)
    summary = dict(sequences=len(results), auc=float(np.mean([x["auc"] for x in results])),
                   dp20=float(np.mean([x["dp20"] for x in results])), per_sequence=results)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="experiments/base_plus.yaml")
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sequence")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", default="output/eval.json")
    run(p.parse_args())
