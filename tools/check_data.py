import argparse
import json
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sst_samtrack.data import discover_sequences


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--bands", type=int, required=True)
    p.add_argument("--mosaic-cell", type=int)
    p.add_argument("--scale", type=float, required=True)
    p.add_argument("--annotation-scale", type=float, default=1.0)
    p.add_argument("--full", action="store_true", help="decode every frame; slow")
    args = p.parse_args()
    errors = []
    sequences = discover_sequences(args.root, args.bands, args.mosaic_cell, args.scale,
                                   annotation_scale=args.annotation_scale, errors=errors)
    checked = 0
    for seq in sequences:
        ids = range(len(seq.frames)) if args.full else sorted({0, len(seq.frames) // 2, len(seq.frames) - 1})
        for index in ids:
            try:
                frame = seq.frame(index)
                box = seq.boxes_xywh[index]
                if not torch.isfinite(box).all() or (box[2:] <= 0).any():
                    raise ValueError("invalid bbox")
                if not torch.isfinite(frame).all():
                    raise ValueError("nonfinite cube")
                checked += 1
            except Exception as exc:
                errors.append(dict(sequence=seq.name, index=index, error=repr(exc)))
    print(json.dumps(dict(sequences=len(sequences), total_frames=sum(len(s.frames) for s in sequences),
                          checked_frames=checked, bands=args.bands, full=args.full, errors=errors), indent=2))
    if errors: raise SystemExit(1)


if __name__ == "__main__": main()
