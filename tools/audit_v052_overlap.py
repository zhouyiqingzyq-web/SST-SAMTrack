"""Check exact frame-byte overlap for same-name official train/test sequences."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    training, validation = root / 'training', root / 'validation'
    result = {'training_root': str(training), 'validation_root': str(validation),
              'same_name_sequences': {}, 'compared_frames': {},
              'exact_shared_frame_hashes': {}}
    for domain in ('RedNIR', 'VIS', 'NIR'):
        train_dir, val_dir = training / ('HSI-' + domain), validation / ('HSI-' + domain)
        shared = sorted({p.name for p in train_dir.iterdir() if p.is_dir()} &
                        {p.name for p in val_dir.iterdir() if p.is_dir()})
        result['same_name_sequences'][domain] = shared
        for name in shared:
            a = train_dir / name
            b = val_dir / name
            a = a / 'img' if (a / 'img').is_dir() else a
            b = b / 'img' if (b / 'img').is_dir() else b
            train_frames, validation_frames = list(a.glob('*.png')), list(b.glob('*.png'))
            if not train_frames or not validation_frames:
                raise ValueError('same-name sequence has no PNG frames: ' + name)
            result['compared_frames'][domain + '/' + name] = [len(train_frames), len(validation_frames)]
            train_hashes = {digest(p): p.name for p in train_frames}
            matches = [p.name for p in validation_frames if digest(p) in train_hashes]
            if matches:
                result['exact_shared_frame_hashes'][domain + '/' + name] = matches
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'same_name_count': sum(map(len, result['same_name_sequences'].values())),
                      'exact_overlap_count': sum(map(len, result['exact_shared_frame_hashes'].values()))}))
    if result['exact_shared_frame_hashes']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
