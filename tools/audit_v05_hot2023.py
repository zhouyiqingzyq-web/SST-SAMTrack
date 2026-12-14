"""Read-only audit of official HOT2023 HSI splits; writes one training manifest."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def scan(root):
    result = {}
    for domain, bands in [('RedNIR', 15), ('VIS', 16), ('NIR', 25)]:
        folder = root / ('HSI-' + domain)
        sequences = {}
        for sequence in sorted(p for p in folder.iterdir() if p.is_dir()):
            gt = sequence / 'groundtruth_rect.txt'
            if not gt.is_file():
                raise FileNotFoundError(gt)
            images = sequence / 'img' if (sequence / 'img').is_dir() else sequence
            frames = sorted(images.glob('*.png'))
            first = gt.read_text().splitlines()[0]
            boxes = np.atleast_2d(np.loadtxt(gt, delimiter=',' if ',' in first else None))
            if not frames or boxes.shape != (len(frames), 4):
                raise ValueError(f'frame/GT mismatch: {sequence}: {len(frames)} frames, {boxes.shape} GT')
            if not np.isfinite(boxes).all():
                raise ValueError(f'nonfinite GT: {gt}')
            sequences[sequence.name] = dict(frames=len(frames), gt_sha256=digest(gt),
                                            first_frame=frames[0].name, last_frame=frames[-1].name)
        result[domain] = dict(bands=bands, sequences=list(sequences), sequence_details=sequences,
                              sequence_count=len(sequences), frame_count=sum(x['frames'] for x in sequences.values()))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023')
    parser.add_argument('--out', default='docs/v05/hot2023_full_train_manifest.json')
    args = parser.parse_args()
    root = Path(args.root).resolve(strict=True)
    train, validation = root / 'training', root / 'validation'
    if not train.is_dir() or not validation.is_dir():
        raise FileNotFoundError('official training or validation split missing')
    train_domains, test_domains = scan(train), scan(validation)
    overlap = {d: sorted(set(train_domains[d]['sequences']) & set(test_domains[d]['sequences']))
               for d in train_domains}
    manifest = dict(protocol='official_full_train', root=str(train), validation_root=str(validation),
                    domains=train_domains, validation_summary={d: dict(sequence_count=x['sequence_count'],
                    frame_count=x['frame_count']) for d, x in test_domains.items()},
                    same_domain_name_overlap=overlap,
                    train_sequence_count=sum(x['sequence_count'] for x in train_domains.values()),
                    train_frame_count=sum(x['frame_count'] for x in train_domains.values()))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(train={d: (x['sequence_count'], x['frame_count']) for d, x in train_domains.items()},
                          validation={d: (x['sequence_count'], x['frame_count']) for d, x in test_domains.items()},
                          overlap=overlap, manifest_sha256=digest(out)), ensure_ascii=False))


if __name__ == '__main__':
    main()
