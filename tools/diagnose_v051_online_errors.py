"""Read saved v0.5.1 predictions and diagnose online crop visibility.

This is a retrospective geometry check, not a new tracker evaluation. GT is
used only after predictions were saved. Reported frame rates differ from OPE's
sequence-averaged AUC and must not be presented as new online test scores.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def _load_predictions(path: Path, expected: int) -> np.ndarray:
    boxes = np.loadtxt(path, delimiter=",", dtype=np.float64).reshape(-1, 4)
    if boxes.shape != (expected, 4) or not np.isfinite(boxes).all():
        raise ValueError(f"invalid prediction count/values: {path}")
    return boxes


def _nonoverlap_with_next_gt(previous: np.ndarray, next_gt: np.ndarray) -> np.ndarray:
    # Mirrors sample_target's crop size and Python's round-to-even origin.
    side = np.ceil(4.0 * np.sqrt(previous[:, 2] * previous[:, 3]))
    left = np.rint(previous[:, 0] + 0.5 * previous[:, 2] - 0.5 * side)
    top = np.rint(previous[:, 1] + 0.5 * previous[:, 3] - 0.5 * side)
    return ((next_gt[:, 0] + next_gt[:, 2] <= left) |
            (next_gt[:, 0] >= left + side) |
            (next_gt[:, 1] + next_gt[:, 3] <= top) |
            (next_gt[:, 1] >= top + side))


def _one_epoch(root: Path, epoch: int, sequences: list) -> dict:
    metrics_path = root / "official_validation_all_epochs" / f"epoch_{epoch:04d}" / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    if metrics["status"] != "PASS" or metrics["sequence_count"] != len(sequences):
        raise ValueError(f"incomplete epoch: {metrics_path}")
    results = Path(metrics["result_dir"])
    aggregate = {domain: {"pairs": 0, "pred_miss": 0, "gt_miss": 0,
                           "pred_only_miss": 0, "center_bad": 0,
                           "pred_miss_and_center_bad": 0}
                 for domain in ("all", "rednir", "vis", "nir")}
    sequence_stats = []
    for sequence in sequences:
        gt = np.asarray(sequence.ground_truth_rect, dtype=np.float64)
        pred = _load_predictions(results / (sequence.name + ".txt"), len(gt))
        domain = sequence.name.split("__", 1)[0]
        if domain not in aggregate:
            raise ValueError(f"unknown domain in {sequence.name}")
        previous_gt, next_gt = gt[:-1], gt[1:]
        previous_pred, current_pred = pred[:-1], pred[1:]
        valid = (np.isfinite(previous_gt).all(axis=1) &
                 np.isfinite(next_gt).all(axis=1) &
                 (previous_gt[:, 2:] > 0).all(axis=1) &
                 (next_gt[:, 2:] > 0).all(axis=1) &
                 (previous_pred[:, 2:] > 0).all(axis=1) &
                 (current_pred[:, 2:] > 0).all(axis=1))
        if valid.sum() == 0:
            raise ValueError(f"no valid adjacent GT frames: {sequence.name}")
        pred_miss = _nonoverlap_with_next_gt(previous_pred[valid], next_gt[valid])
        gt_miss = _nonoverlap_with_next_gt(previous_gt[valid], next_gt[valid])
        next_centers = next_gt[valid, :2] + 0.5 * next_gt[valid, 2:]
        pred_centers = current_pred[valid, :2] + 0.5 * current_pred[valid, 2:]
        center_bad = (np.linalg.norm(next_centers - pred_centers, axis=1) > 20)
        counts = {"pairs": int(valid.sum()),
                  "pred_miss": int(pred_miss.sum()),
                  "gt_miss": int(gt_miss.sum()),
                  "pred_only_miss": int((pred_miss & ~gt_miss).sum()),
                  "center_bad": int(center_bad.sum()),
                  "pred_miss_and_center_bad": int((pred_miss & center_bad).sum())}
        sequence_stats.append({"name": sequence.name, **counts})
        for group in ("all", domain):
            for name, value in counts.items():
                aggregate[group][name] += value
    return {"epoch": epoch, "auc_percent": metrics["auc_percent"],
            "dp20_percent": metrics["dp20_percent"],
            "checkpoint_sha256": metrics["checkpoint_sha256"],
            "counts": aggregate, "per_sequence": sequence_stats}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root", required=True)
    parser.add_argument("--e0-root", required=True)
    parser.add_argument("--e1a-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    os.environ["SST_HOT2023_VALIDATION"] = args.validation_root
    from lib.test.evaluation import get_dataset

    sequences = list(get_dataset("sst_hot2023_all"))
    if len(sequences) != 87:
        raise ValueError(f"expected 87 official validation sequences, got {len(sequences)}")
    runs = {}
    for label, path in (("e0", args.e0_root), ("e1a", args.e1a_root)):
        epochs = [_one_epoch(Path(path), epoch, sequences) for epoch in range(1, 31)]
        auc = np.array([item["auc_percent"] for item in epochs])
        miss = np.array([item["counts"]["all"]["pred_miss"] /
                         item["counts"]["all"]["pairs"] for item in epochs])
        runs[label] = {"root": path, "epochs": epochs,
                       "auc_vs_pred_miss_pearson": float(np.corrcoef(auc, miss)[0, 1])}
    output = {"status": "RETROSPECTIVE_DIAGNOSTIC", "dataset": "sst_hot2023_all",
              "validation_root": args.validation_root,
              "method": "Saved boxes; next-frame GT intersects crop from prior predicted/GT box; exact sample_target crop side and rounded origin; no inference rerun.",
              "runs": runs}
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, indent=2) + "\n")
    for label, run in runs.items():
        for epoch in (4, 30):
            entry = run["epochs"][epoch - 1]
            print(label, epoch, entry["counts"]["all"])
        print(label, "auc_vs_pred_miss_pearson", run["auc_vs_pred_miss_pearson"])
    print(target)


if __name__ == "__main__":
    main()
