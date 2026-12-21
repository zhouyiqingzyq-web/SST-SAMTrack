"""Paired v0.5.1 online crop/history diagnostics on a declared video prefix.

Oracle previous boxes are used only for an offline counterfactual input crop.
These outputs are not official online tracking scores or model-selection data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from lib.test.evaluation import get_dataset
from lib.test.tracker.sst_samtrack import SSTSAMTrackTracker
from lib.test.utils import TrackerParams
from sst_samtrack.data import box_pixel_xyxy, read_hsi
from sst_samtrack_v05.group_temporal import GroupHistory


DOMAIN = {"rednir": (0, 15, 4), "vis": (1, 16, 4), "nir": (2, 25, 5)}


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    left = np.maximum(a[:2], b[:2])
    right = np.minimum(a[:2] + a[2:], b[:2] + b[2:])
    intersection = np.prod(np.maximum(0, right - left))
    union = np.prod(a[2:]) + np.prod(b[2:]) - intersection
    return float(intersection / union) if union > 0 else 0.0


def _score(predictions: list, gt: np.ndarray) -> dict:
    overlaps, errors = [], []
    for prediction, target in zip(predictions, gt):
        if not np.isfinite(target).all() or (target[2:] <= 0).any():
            continue
        overlaps.append(_iou(np.asarray(prediction), target))
        errors.append(float(np.linalg.norm(np.asarray(prediction[:2]) +
                                           np.asarray(prediction[2:]) / 2 -
                                           target[:2] - target[2:] / 2)))
    return {"valid_frames": len(overlaps),
            "mean_overlap_percent": float(np.mean(overlaps) * 100),
            "dp20_percent": float(np.mean(np.asarray(errors) <= 20) * 100),
            "center_error_over20_frames": int(np.sum(np.asarray(errors) > 20))}


def _run(tracker: SSTSAMTrackTracker, sequence, frame_limit: int,
         mode: str, history_probe: bool) -> dict:
    domain_name = sequence.name.split("__", 1)[0]
    domain_id, bands, cell = DOMAIN[domain_name]
    tracker.domain_id = domain_id
    model = tracker.online.model
    gt = np.asarray(sequence.ground_truth_rect[:frame_limit], dtype=np.float64)
    if (not np.isfinite(gt[0]).all()) or (gt[0, 2:] <= 0).any():
        raise ValueError("invalid first-frame GT")

    def read_frame(index):
        return read_hsi(sequence.frames[index], bands, cell, scale=tracker.params.cfg.DATA.NATIVE_SCALE)

    first = read_frame(0)
    tracker.online.initialize(first, gt[0].tolist(), domain=domain_id)
    predictions = [gt[0].tolist()]
    probes = []
    last_valid_gt = gt[0].copy()
    oracle_gt_fallback_frames = 0
    original_forward = model.forward_step
    if history_probe:
        def forward_with_probe(search, template_state, history, band_mask, domain, frame_id,
                               wavelengths=None, crop_box_image=None):
            # Both calls see exactly the same current Search crop and template.
            no_history, _ = original_forward(
                search, template_state, GroupHistory(), band_mask, domain, frame_id,
                wavelengths=wavelengths, crop_box_image=crop_box_image)
            actual, context = original_forward(
                search, template_state, history, band_mask, domain, frame_id,
                wavelengths=wavelengths, crop_box_image=crop_box_image)
            alternate_box = model.head.decode(no_history, use_hann=True)[0]
            actual_box = model.head.decode(actual, use_hann=True)[0]
            probes.append({"frame": int(frame_id.item()),
                           "history_entries": len(history.recent),
                           "decoded_crop_box_max_abs": float((alternate_box - actual_box).abs().max()),
                           "score_map_max_abs": float((no_history["score_map"] -
                                                       actual["score_map"]).abs().max())})
            return actual, context
        model.forward_step = forward_with_probe
    try:
        for frame in range(1, frame_limit):
            if mode != "normal":
                prior_gt = gt[frame - 1]
                if np.isfinite(prior_gt).all() and (prior_gt[2:] > 0).all():
                    last_valid_gt = prior_gt.copy()
                else:
                    oracle_gt_fallback_frames += 1
                ground_truth = torch.tensor(last_valid_gt, device=tracker.online.device,
                                            dtype=first.dtype)
                predicted_xyxy = tracker.online.previous
                predicted_size = predicted_xyxy[2:] - predicted_xyxy[:2]
                predicted_center = (predicted_xyxy[2:] + predicted_xyxy[:2]) / 2
                ground_truth_center = ground_truth[:2] + ground_truth[2:] / 2
                if mode == "oracle_previous_crop":
                    center, size = ground_truth_center, ground_truth[2:]
                elif mode == "oracle_center_only":
                    center, size = ground_truth_center, predicted_size
                elif mode == "oracle_size_only":
                    center, size = predicted_center, ground_truth[2:]
                else:
                    raise ValueError(f"unsupported crop mode: {mode}")
                box_xywh = torch.cat((center - size / 2, size))
                tracker.online.previous = box_pixel_xyxy(box_xywh)
            result = tracker.online.track(read_frame(frame), domain=domain_id)
            predictions.append(result["target_bbox"])
    finally:
        if history_probe:
            model.forward_step = original_forward
    scored = _score(predictions, gt)
    if probes:
        scored["history_probe"] = {
            "frames_with_history": sum(row["history_entries"] > 0 for row in probes),
            "max_decoded_crop_box_abs": max(row["decoded_crop_box_max_abs"] for row in probes),
            "mean_decoded_crop_box_abs": float(np.mean(
                [row["decoded_crop_box_max_abs"] for row in probes])),
            "max_score_map_abs": max(row["score_map_max_abs"] for row in probes),
            "per_frame": probes}
    return {"mode": mode, "summary": scored, "predictions_xywh": predictions,
            "oracle_gt_fallback_frames": oracle_gt_fallback_frames}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--saved-results", required=True, type=Path)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--max-frames", type=int, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--history-probe", action="store_true")
    parser.add_argument("--factorize-crop", action="store_true",
                        help="also run GT center with predicted size and predicted center with GT size")
    args = parser.parse_args()
    if not 2 <= args.max_frames <= 2000:
        parser.error("max-frames must be in [2,2000]")
    if not args.validation_root.is_dir() or args.validation_root.name != "validation":
        parser.error("validation-root must point to HOT2023 official validation")
    import os
    os.environ["SST_HOT2023_VALIDATION"] = str(args.validation_root)
    dataset = {item.name: item for item in get_dataset("sst_hot2023_all")}
    sequence = dataset[args.sequence]
    frame_limit = min(args.max_frames, len(sequence.frames))
    cfg = deepcopy(base_cfg)
    update_config_from_file(str(args.config), cfg)
    if not cfg.MODEL.V051.ENABLED:
        parser.error("v0.5.1 configuration required")
    params = TrackerParams()
    params.cfg = cfg
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE
    params.checkpoint = str(args.checkpoint)
    params.device = args.device
    params.save_all_boxes = False
    params.spectral_domain = DOMAIN[args.sequence.split("__", 1)[0]][0]
    tracker = SSTSAMTrackTracker(params, "sst_hot2023_all")
    if args.history_probe and tracker.online.model.config.temporal_mode != "recurrent":
        parser.error("history probe requires recurrent mode")
    saved = np.loadtxt(args.saved_results / (args.sequence + ".txt"),
                       delimiter=",", dtype=np.float64).reshape(-1, 4)[:frame_limit]
    if len(saved) != frame_limit:
        raise ValueError("saved evaluation does not cover requested prefix")
    normal = _run(tracker, sequence, frame_limit, "normal", args.history_probe)
    recomputed_integer = np.trunc(np.asarray(normal["predictions_xywh"]))
    difference = np.abs(recomputed_integer - saved)
    parity = {"mismatched_rows": int(np.any(difference != 0, axis=1).sum()),
              "max_abs_integer_box_difference": float(difference.max()),
              "saved_rows": int(len(saved))}
    if parity["mismatched_rows"]:
        raise RuntimeError(f"normal online output does not reproduce saved result: {parity}")
    oracle = _run(tracker, sequence, frame_limit, "oracle_previous_crop", False)
    factorized = ({mode: _run(tracker, sequence, frame_limit, mode, False)
                   for mode in ("oracle_center_only", "oracle_size_only")}
                  if args.factorize_crop else {})
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    output = {"status": "PASS_DIAGNOSTIC", "sequence": args.sequence,
              "frames": frame_limit, "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": digest.hexdigest(), "config": str(args.config),
              "saved_result_parity": parity,
              "normal": normal, "oracle_previous_crop": oracle, **factorized,
              "limitation": "Oracle uses previous-frame GT to set search crop only; if a GT box is invalid, it uses the last valid GT box and records the count. This is an offline counterfactual, not causal online tracking or official AUC."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    normal_brief = dict(normal["summary"])
    if "history_probe" in normal_brief:
        normal_brief["history_probe"] = {
            key: value for key, value in normal_brief["history_probe"].items()
            if key != "per_frame"}
    print(json.dumps({"status": output["status"], "sequence": args.sequence,
                      "frames": frame_limit, "parity": parity,
                      "normal": normal_brief,
                      "oracle_previous_crop": oracle["summary"],
                      **{key: value["summary"] for key, value in factorized.items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
