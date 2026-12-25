"""Offline R0c closed-loop geometry diagnostics.

This tool never calls the tracker and never changes a checkpoint.  It joins
saved online boxes with HOT2023 annotations, reconstructs the exact
``sample_target`` search window from the previous prediction, and reports
center/scale error, target coverage and the Hann weight at the decoded center.
GT is used only for retrospective diagnosis; it is not a training signal.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _boxes(path: Path, n: int) -> np.ndarray:
    x = np.loadtxt(path, delimiter=",", dtype=np.float64).reshape(-1, 4)
    if x.shape != (n, 4) or not np.isfinite(x).all():
        raise ValueError(f"invalid prediction file: {path}")
    return x


def _iou(a, b):
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    x1, y1 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    x2, y2 = np.minimum(ax2, bx2), np.minimum(ay2, by2)
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    return inter / np.maximum(union, 1e-9)


def _hann_at(cx, cy, size=16):
    # CenterHead decodes a 16x16 score map after multiplying hann2d.
    ix = np.clip(np.rint(cx * size), 0, size - 1).astype(int)
    iy = np.clip(np.rint(cy * size), 0, size - 1).astype(int)
    wx = .5 * (1 - np.cos(2 * np.pi * ix / max(size - 1, 1)))
    wy = .5 * (1 - np.cos(2 * np.pi * iy / max(size - 1, 1)))
    return wx * wy


def _one(seq, pred, search_factor=4.0, search_size=256):
    gt = np.asarray(seq.ground_truth_rect, dtype=np.float64)
    if len(gt) != len(pred):
        raise ValueError(f"frame count mismatch for {seq.name}")
    if len(gt) < 2:
        return []
    prev_p, cur_g = pred[:-1], gt[1:]
    prev_g, cur_p = gt[:-1], pred[1:]
    valid = ((prev_p[:, 2:] > 0).all(1) & (cur_g[:, 2:] > 0).all(1) &
             (prev_g[:, 2:] > 0).all(1) & (cur_p[:, 2:] > 0).all(1))
    rows = []
    for i in np.flatnonzero(valid):
        p, g, pg = prev_p[i], cur_g[i], prev_g[i]
        side = math.ceil(search_factor * math.sqrt(max(p[2] * p[3], 1e-9)))
        left = round(float(p[0] + .5 * p[2] - .5 * side))
        top = round(float(p[1] + .5 * p[3] - .5 * side))
        gx1, gy1, gx2, gy2 = g[0], g[1], g[0] + g[2], g[1] + g[3]
        ix1, iy1 = max(left, gx1), max(top, gy1)
        ix2, iy2 = min(left + side, gx2), min(top + side, gy2)
        coverage = max(0., ix2 - ix1) * max(0., iy2 - iy1) / max(g[2] * g[3], 1e-9)
        pc = p[:2] + .5 * p[2:]
        gc = g[:2] + .5 * g[2:]
        center_error = float(np.linalg.norm(pc - gc))
        scale_error = float(abs(math.log(max(p[2] * p[3], 1e-9) /
                                      max(g[2] * g[3], 1e-9))))
        motion = float(np.linalg.norm((cur_g[i, :2] + .5 * cur_g[i, 2:]) -
                                      (prev_g[i, :2] + .5 * prev_g[i, 2:])))
        scale_change = float(max(g[2] / max(pg[2], 1e-9), pg[2] / max(g[2], 1e-9),
                                g[3] / max(pg[3], 1e-9), pg[3] / max(g[3], 1e-9)))
        # Current prediction is in the current crop coordinate system in the
        # saved result only indirectly; use its normalized box center as the
        # Hann diagnostic proxy and keep it explicitly separate from coverage.
        current_pc = cur_p[i, :2] + .5 * cur_p[i, 2:]
        crop_cx = (float(current_pc[0]) - left) / max(side, 1)
        crop_cy = (float(current_pc[1]) - top) / max(side, 1)
        hann = float(_hann_at(np.array([crop_cx]), np.array([crop_cy]))[0])
        rows.append(dict(sequence=seq.name, frame=int(i + 1), center_error=center_error,
                         scale_log_error=scale_error, coverage=float(coverage),
                         hann_weight=hann, iou=float(_iou(p[None], g[None])[0]),
                         small=bool(min(g[2], g[3]) < 40), fast=bool(motion > 20),
                         scale_change=bool(scale_change > 1.25), lost=bool(coverage == 0)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--validation-root', type=Path, default=None)
    args = ap.parse_args()
    metrics = json.loads(args.metrics.read_text())
    import os
    if args.validation_root:
        os.environ['SST_HOT2023_VALIDATION'] = str(args.validation_root)
    from lib.test.evaluation import get_dataset
    seqs = list(get_dataset(metrics.get('dataset', 'sst_hot2023_all')))
    result_dir = Path(metrics['result_dir'])
    rows = []
    for seq in seqs:
        rows.extend(_one(seq, _boxes(result_dir / f'{seq.name}.txt', len(seq.ground_truth_rect))))
    groups = {'all': rows, 'small': [r for r in rows if r['small']],
              'fast': [r for r in rows if r['fast']],
              'scale_change': [r for r in rows if r['scale_change']],
              'lost': [r for r in rows if r['lost']]}
    summary = {}
    for name, values in groups.items():
        summary[name] = {'frames': len(values),
                         'center_error_mean': float(np.mean([r['center_error'] for r in values])) if values else None,
                         'scale_log_error_mean': float(np.mean([r['scale_log_error'] for r in values])) if values else None,
                         'coverage_mean': float(np.mean([r['coverage'] for r in values])) if values else None,
                         'lost_rate': float(np.mean([r['lost'] for r in values])) if values else None,
                         'hann_weight_mean': float(np.mean([r['hann_weight'] for r in values])) if values else None}
    out = {'status': 'RETROSPECTIVE_DIAGNOSTIC', 'checkpoint': metrics.get('checkpoint'),
           'metrics': str(args.metrics), 'summary': summary, 'frames': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print(args.output)


if __name__ == '__main__':
    main()
