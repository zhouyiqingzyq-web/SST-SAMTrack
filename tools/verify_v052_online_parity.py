"""Historical E0 checkpoint diagnostic: identical v0.5.1 and R0a online steps."""
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from copy import deepcopy
from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from lib.train.dataset.hot2023_native import HOT2023Native
from sst_samtrack.online import OnlineTracker
from sst_samtrack_v051.model import SSTSAMTrackV051, V051Config
from sst_samtrack_v052.model import SSTSAMTrackV052, V052Config


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: verify_v052_online_parity.py HISTORICAL_E0_CHECKPOINT')
    path = Path(sys.argv[1])
    expected = Path(str(path) + '.sha256').read_text().strip()
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    if digest != expected:
        raise ValueError('historical E0 checkpoint SHA256 mismatch')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['net_type'] != 'SSTSAMTrackV051':
        raise ValueError('expected v0.5.1 E0 checkpoint')
    old_config = V051Config(**saved['sst_samtrack']['model_config'])
    if old_config.temporal_mode != 'legacy_history':
        raise ValueError('expected E0 legacy temporal mode')
    new_config = V052Config(**asdict(old_config), experiment_stage='r0a')
    cfg = deepcopy(base_cfg)
    update_config_from_file('experiments/sst_samtrack/v052_r0a_hot2023_full_b4.yaml', cfg)
    old = SSTSAMTrackV051(old_config, cfg, initialize_pretrained=False)
    new = SSTSAMTrackV052(new_config, cfg, initialize_pretrained=False)
    old.load_state_dict(saved['net'], strict=True)
    new.load_state_dict(saved['net'], strict=True)
    if set(old.state_dict()) != set(new.state_dict()):
        raise AssertionError('R0a parameter graph differs from E0')
    if not torch.cuda.is_available():
        raise RuntimeError('real online parity requires CUDA')
    torch.set_num_threads(2)
    root = Path(os.environ.get('SST_HOT2023_TRAIN_ROOT',
        '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/training'))
    domain_root = root / 'HSI-RedNIR'
    names = sorted(folder.name for folder in domain_root.iterdir()
                   if folder.is_dir() and (folder / 'groundtruth_rect.txt').is_file())
    sequences = HOT2023Native(domain_root, 'RedNIR', names).sequences
    sequence = next(seq for seq in sequences if len(seq.frames) >= 3 and
                    bool((seq.boxes_xywh[0, 2:] > 0).all()))
    old_tracker = OnlineTracker(old, device='cuda:0')
    new_tracker = OnlineTracker(new, device='cuda:0')
    image = sequence.frame(0)
    first_box = sequence.boxes_xywh[0].tolist()
    old_tracker.initialize(image, first_box, domain=0)
    new_tracker.initialize(image, first_box, domain=0)
    errors = []
    with torch.inference_mode():
        for index in (1, 2):
            image = sequence.frame(index)
            a = old_tracker.track(image, domain=0)
            b = new_tracker.track(image, domain=0)
            errors.append(max(abs(x-y) for x, y in zip(a['target_bbox'], b['target_bbox'])))
            errors.append(abs(a['score'] - b['score']))
    if max(errors) > 1e-6:
        raise AssertionError(f'R0a online parity mismatch: {errors}')
    print('V052_ONLINE_PARITY ' + json.dumps({
        'status': 'PASS', 'source': 'historical internal-split E0 epoch checkpoint',
        'diagnostic_only': True, 'sha256': digest, 'sequence': sequence.name,
        'domain': 'Red-NIR', 'tracked_frames': 2,
        'max_box_or_score_difference': max(errors),
        'gpu': torch.cuda.get_device_name(),
        'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}))


if __name__ == '__main__':
    main()
