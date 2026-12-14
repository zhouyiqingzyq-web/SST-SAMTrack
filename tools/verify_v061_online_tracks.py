"""Diagnostic full online tracking on one official training video per domain."""
import json
import argparse
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from lib.train.dataset.hot2023_native import HOT2023Native
from sst_samtrack.online import OnlineTracker
from sst_samtrack_v061.config import model_config_from_checkpoint
from sst_samtrack_v061.model import SSTSAMTrackV061


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='v061_e6_pilot_b4')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    cfg = deepcopy(base_cfg)
    update_config_from_file('experiments/sst_samtrack/' + args.config + '.yaml', cfg)
    checkpoint = (Path('output') / 'v061_e6_pilot_b4' / 'checkpoints/train/sst_samtrack' /
                  args.config / 'SSTSAMTrackV061_ep0002.pth.tar')
    import hashlib
    hasher = hashlib.sha256()
    with checkpoint.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    if digest != Path(str(checkpoint)+'.sha256').read_text().strip():
        raise ValueError('Pilot checkpoint hash mismatch')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = SSTSAMTrackV061(model_config_from_checkpoint(saved), cfg, initialize_pretrained=False)
    model.load_state_dict(saved['net'], strict=True)
    model.cuda().eval()
    root = Path(json.loads(Path(cfg.DATA.V05_MANIFEST).read_text())['root'])
    chosen = [('RedNIR', 'partylights3'), ('VIS', 'bus'), ('NIR', 'car19')]
    results = {}
    for domain, name in chosen:
        dataset = HOT2023Native(root / ('HSI-' + domain), domain, [name], cfg.DATA.NATIVE_SCALE)
        sequence = dataset.sequences[0]
        tracker = OnlineTracker(model, device='cuda:0', template_size=128,
                                search_size=256, factor=4.0, template_factor=2.0)
        first = sequence.frame(0)
        tracker.initialize(first, sequence.boxes_xywh[0].tolist(), domain=dataset.domain_id)
        start = time.monotonic()
        for index in range(1, len(sequence.frames)):
            result = tracker.track(sequence.frame(index), domain=dataset.domain_id)
            box = torch.tensor(result['target_bbox'])
            if not torch.isfinite(box).all() or (box[2:] <= 0).any():
                raise ValueError(f'nonfinite or invalid prediction {domain}/{name}/{index}')
        torch.cuda.synchronize()
        results[domain] = dict(sequence=name, frames=len(sequence.frames),
                               processed=len(sequence.frames)-1,
                               history_shape=list(tracker.history.shape),
                               elapsed_s=time.monotonic()-start)
    print('V061_ONLINE_TRACKS ' + json.dumps(dict(python=sys.executable,
          gpu=torch.cuda.get_device_name(0), visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
          status='DIAGNOSTIC', results=results)))


if __name__ == '__main__':
    main()
