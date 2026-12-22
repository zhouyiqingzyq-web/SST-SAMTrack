"""Summarize one complete SST checkpoint evaluation with the inherited metric code."""

import argparse
import hashlib
import json
import os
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
    parser.add_argument("--dataset-name", default="sst_hot2020")
    parser.add_argument("--sequence", action="append",
                        help="repeat to summarize a declared subset of sequences")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    development_manifest_env = {
        'sst_hot2023_development_all': ('SST_V07_MANIFEST', 'internal_development'),
        'sst_hot2023_v051_development_all': ('SST_V051_MANIFEST', 'v051_internal_development'),
    }
    if args.dataset_name in development_manifest_env:
        env_name, required_protocol = development_manifest_env[args.dataset_name]
        manifest_path = os.environ.get(env_name)
        if not manifest_path:
            raise ValueError('development metrics require ' + env_name)
        manifest = json.loads(Path(manifest_path).read_text())
        if (manifest.get('protocol') != required_protocol or
                Path(manifest['root']).resolve() != args.test_root.resolve() or
                args.test_root.resolve().name != 'training'):
            raise ValueError('metric root differs from train-derived development split')

    sidecar = Path(str(args.checkpoint) + ".sha256")
    expected_digest = sidecar.read_text().strip()
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_digest or expected_digest != args.checkpoint_sha256:
        raise ValueError("checkpoint SHA-256 does not match sidecar and requested digest")

    dataset = get_dataset(args.dataset_name)
    if args.sequence is not None:
        requested = set(args.sequence)
        dataset = [item for item in dataset if item.name in requested]
        if len(dataset) != len(requested):
            raise RuntimeError('one or more requested evaluation sequences are absent')
    if not dataset:
        raise RuntimeError("requested evaluation sequence split is empty")
    trackers = trackerlist("sst_samtrack", args.tracker_param, args.dataset_name, args.save_name)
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

    # A track that has no valid first-frame box cannot be initialized under
    # the one-shot online protocol. Keep its predictions on disk and record
    # the exclusion explicitly; both development candidates use this split.
    dataset_sequence_count = len(dataset)
    excluded_sequences = []
    if args.dataset_name in development_manifest_env:
        valid_initialization = []
        for sequence in dataset:
            first_box = torch.as_tensor(sequence.ground_truth_rect[0])
            if (not bool(torch.isfinite(first_box).all()) or
                    not bool((first_box[2:] > 0).all())):
                excluded_sequences.append({
                    'name': sequence.name,
                    'reason': 'invalid first-frame ground-truth box',
                    'first_frame_box': first_box.tolist(),
                })
            else:
                valid_initialization.append(sequence)
        dataset = valid_initialization
        if not dataset:
            raise RuntimeError('no development sequence has a valid initial box')
        if excluded_sequences:
            print('Excluded {} development sequences without a valid initial box: {}'.format(
                len(excluded_sequences), ', '.join(item['name'] for item in excluded_sequences)),
                flush=True)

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

    per_domain = {}
    if args.dataset_name in ("sst_hot2023_all", "sst_hot2023_internal_all",
                             "sst_hot2023_development_all",
                             "sst_hot2023_v051_development_all"):
        for domain in ("rednir", "vis", "nir"):
            indices = torch.tensor([sequence.dataset.endswith("_" + domain)
                                    for sequence in dataset], dtype=torch.bool)
            if not bool(indices.any()):
                if args.sequence is not None:
                    continue
                raise RuntimeError("HOT2023 ALL is missing domain " + domain)
            domain_auc_curve, domain_auc = get_auc_curve(success[indices], valid[indices])
            domain_precision_curve, domain_dp20 = get_prec_curve(
                precision[indices], valid[indices])
            per_domain[domain] = {
                "sequence_count": int(indices.sum()),
                "auc_percent": float(domain_auc[0]),
                "dp20_percent": float(domain_dp20[0]),
                "op50_percent": float(domain_auc_curve[0, op50_index]),
                "op75_percent": float(domain_auc_curve[0, op75_index]),
                "success_curve_percent": domain_auc_curve[0].tolist(),
                "precision_curve_percent": domain_precision_curve[0].tolist(),
            }

    report = {
        "status": "PASS",
        "epoch": args.epoch,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": args.checkpoint_sha256,
        "test_root": str(args.test_root.resolve()),
        "dataset": args.dataset_name,
        "requested_sequences": args.sequence,
        "sequence_count": len(dataset),
        "dataset_sequence_count": dataset_sequence_count,
        "excluded_sequences": excluded_sequences,
        "auc_percent": float(auc[0]),
        "dp20_percent": float(dp20[0]),
        "op50_percent": float(auc_curve[0, op50_index]),
        "op75_percent": float(auc_curve[0, op75_index]),
        "success_thresholds": overlap_thresholds,
        "success_curve_percent": auc_curve[0].tolist(),
        "precision_thresholds_pixels": eval_data["threshold_set_center"],
        "precision_curve_percent": precision_curve[0].tolist(),
        "per_sequence": per_sequence,
        "per_domain": per_domain,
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
