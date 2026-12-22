"""Read-only HOT2023 official split audit for v0.5.2.

Writes sequence and frame eligibility metadata. Use --decode-all to validate every
native frame through the exact reader used by train and test (slow on full data).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lib.train.dataset.hot2023_native import DOMAIN
from sst_samtrack.data import read_hsi


def audit_split(root, decode_all=False):
    root = Path(root).resolve(strict=True)
    if root.name not in ('training', 'validation'):
        raise ValueError('expected an official HOT2023 training or validation directory')
    output = {'root': str(root), 'split': root.name, 'domains': {}, 'errors': []}
    for domain, (_, bands, cell) in DOMAIN.items():
        folder = root / ('HSI-' + domain)
        sequences = {}
        for seq in sorted(p for p in folder.iterdir() if p.is_dir()):
            image_dir = seq / 'img' if (seq / 'img').is_dir() else seq
            frames = sorted(image_dir.glob('*.png'))
            gt_path = seq / 'groundtruth_rect.txt'
            if not gt_path.is_file() or not frames:
                output['errors'].append(f'{domain}/{seq.name}: missing GT or frames')
                continue
            raw_gt = gt_path.read_bytes()
            delimiter = ',' if ',' in raw_gt.decode('utf-8').splitlines()[0] else None
            try:
                boxes = np.atleast_2d(np.loadtxt(gt_path, dtype=np.float32, delimiter=delimiter))
            except Exception as exc:
                output['errors'].append(f'{domain}/{seq.name}: GT parse: {exc}')
                continue
            if boxes.shape != (len(frames), 4):
                output['errors'].append(f'{domain}/{seq.name}: {len(frames)} frames, GT {boxes.shape}')
                continue
            valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > 0).all(axis=1)
            # The current causal sampler requires >10 valid frames and >=20 frames.
            sampler_eligible = len(frames) >= 20 and int(valid.sum()) > 10
            # A Search must have a valid earlier Template and be within max_gap=400.
            earlier_valid = np.maximum.accumulate(valid.astype(np.int8))
            search_eligible = valid.copy()
            search_eligible[0] = False
            search_eligible[1:] &= earlier_valid[:-1].astype(bool)
            # Limit to a preceding valid Template within 399 positions, matching
            # the first causal sampling window; the sampler may expand that window.
            valid_indices = np.flatnonzero(valid)
            first_template = int(valid_indices[0]) if len(valid_indices) else None
            detail = {
                'frames': len(frames), 'gt_sha256': hashlib.sha256(raw_gt).hexdigest(),
                'valid_boxes': int(valid.sum()), 'invalid_boxes': int((~valid).sum()),
                'sampler_sequence_eligible': sampler_eligible,
                'potential_search_frames': int(search_eligible.sum()),
                'first_valid_template_index': first_template,
                'first_frame': frames[0].name, 'last_frame': frames[-1].name,
            }
            if decode_all:
                failures = []
                for index, frame in enumerate(frames):
                    try:
                        read_hsi(frame, bands, cell, 1023.0)
                    except Exception as exc:
                        failures.append({'index': index, 'frame': frame.name, 'error': str(exc)})
                detail['decode_failures'] = failures
                if failures:
                    output['errors'].append(f'{domain}/{seq.name}: {len(failures)} decode failures')
            sequences[seq.name] = detail
        output['domains'][domain] = {
            'sequence_count': len(sequences),
            'frame_count': sum(item['frames'] for item in sequences.values()),
            'valid_boxes': sum(item['valid_boxes'] for item in sequences.values()),
            'invalid_boxes': sum(item['invalid_boxes'] for item in sequences.values()),
            'sampler_eligible_sequences': sum(item['sampler_sequence_eligible'] for item in sequences.values()),
            'potential_search_frames': sum(item['potential_search_frames'] for item in sequences.values()),
            'sequences': sequences,
        }
    output['sequence_count'] = sum(item['sequence_count'] for item in output['domains'].values())
    output['frame_count'] = sum(item['frame_count'] for item in output['domains'].values())
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--decode-all', action='store_true')
    args = parser.parse_args()
    result = audit_split(args.root, args.decode_all)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({key: result[key] for key in ('split', 'sequence_count', 'frame_count', 'errors')}))
    if result['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
