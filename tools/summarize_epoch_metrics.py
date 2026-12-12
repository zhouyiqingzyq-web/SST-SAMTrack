"""Summarize one complete SST checkpoint evaluation with the inherited metric code."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from lib.test.analysis.extract_results import extract_results
from lib.test.analysis.plot_results import get_auc_curve, get_prec_curve
from lib.test.evaluation import get_dataset, trackerlist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--save-name", required=True)
    parser.add_argument("--tracker-param", default="base_plus",
                        help="YAML parameter name; default keeps v0.2 monitor behavior")
    parser.add_argument("--epoch", required=True, type=int)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--test-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    dataset = get_dataset("sst_hot2020")
    if not dataset:
        raise RuntimeError("independent IMEC16 test split is empty")
    trackers = trackerlist("sst_samtrack", args.tracker_param, "sst_hot2020", args.save_name)
    results_dir = Path(trackers[0].results_dir)
    for sequence in dataset:
        result = results_dir / (sequence.name + ".txt")
        if not result.is_file():
            raise FileNotFoundError(result)
        with result.open() as stream:
            rows = sum(bool(line.strip()) for line in stream)
        if rows != len(sequence.frames):
            raise ValueError("{}: {} predictions for {} frames".format(
                sequence.name, rows, len(sequence.frames)))

    eval_data = extract_results(trackers, dataset, args.save_name, skip_missing_seq=False)
    valid = torch.tensor(eval_data["valid_sequence"], dtype=torch.bool)
    if not bool(valid.all()):
        raise RuntimeError("metric extraction excluded one or more sequences")
    success = torch.tensor(eval_data["ave_success_rate_plot_overlap"])
    precision = torch.tensor(eval_data["ave_success_rate_plot_center"])
    auc_curve, auc = get_auc_curve(success, valid)
    precision_curve, dp20 = get_prec_curve(precision, valid)
    overlap_thresholds = eval_data["threshold_set_overlap"]
    op50_index = min(range(len(overlap_thresholds)),
                     key=lambda i: abs(overlap_thresholds[i] - 0.5))
    op75_index = min(range(len(overlap_thresholds)),
                     key=lambda i: abs(overlap_thresholds[i] - 0.75))
    if (abs(overlap_thresholds[op50_index] - 0.5) > 1e-8 or
            abs(overlap_thresholds[op75_index] - 0.75) > 1e-8):
        raise RuntimeError("official overlap thresholds are unexpected")

    per_sequence = []
    for i, sequence in enumerate(dataset):
        per_sequence.append({
            "name": sequence.name,
            "frames": len(sequence.frames),
            "auc_percent": float(success[i, 0].mean() * 100),
            "dp20_percent": float(precision[i, 0, 20] * 100),
            "op50_percent": float(success[i, 0, op50_index] * 100),
            "op75_percent": float(success[i, 0, op75_index] * 100),
            "average_overlap_percent": float(eval_data["avg_overlap_all"][i][0] * 100),
        })

    report = {
        "status": "PASS",
        "epoch": args.epoch,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": args.checkpoint_sha256,
        "test_root": str(args.test_root.resolve()),
        "dataset": "sst_hot2020 (local IMEC16 split at test_root)",
        "sequence_count": len(dataset),
        "auc_percent": float(auc[0]),
        "dp20_percent": float(dp20[0]),
        "op50_percent": float(auc_curve[0, op50_index]),
        "op75_percent": float(auc_curve[0, op75_index]),
        "success_thresholds": overlap_thresholds,
        "success_curve_percent": auc_curve[0].tolist(),
        "precision_thresholds_pixels": eval_data["threshold_set_center"],
        "precision_curve_percent": precision_curve[0].tolist(),
        "per_sequence": per_sequence,
        "result_dir": str(results_dir),
        "eval_data_pickle": str((args.run_dir / "test" / "result_plots" /
                                 args.save_name / "eval_data.pkl").resolve()),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    temp.replace(args.output)
    print("Epoch {}: AUC {:.2f}%, DP@20 {:.2f}%, OP50 {:.2f}%, OP75 {:.2f}% over {} sequences".format(
        args.epoch, report["auc_percent"], report["dp20_percent"],
        report["op50_percent"], report["op75_percent"], len(dataset)), flush=True)


if __name__ == "__main__":
    main()
