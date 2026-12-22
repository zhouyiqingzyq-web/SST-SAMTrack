"""R0c no-SAM checkpoint roundtrip and causal HOT2023 online smoke test."""
from __future__ import annotations

import io
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from lib.train.dataset.hot2023_native import HOT2023Native
from sst_samtrack.online import OnlineTracker
from sst_samtrack_v03.pretrained import load_aqatrack
from sst_samtrack_v04.spectral_vit import load_vipt_blocks
from sst_samtrack_v052.config import model_config_from_cfg
from sst_samtrack_v052.model import SSTSAMTrackV052


def main():
    cfg = deepcopy(base_cfg)
    update_config_from_file(
        'experiments/sst_samtrack/v052_r0c_no_sam_hot2023_full_b4.yaml', cfg)
    config = model_config_from_cfg(cfg)
    if config.experiment_stage != 'r0c' or config.sam_enabled:
        raise AssertionError('expected strict R0c configuration')
    model = SSTSAMTrackV052(config, cfg, initialize_pretrained=False)
    load_aqatrack(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
    load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = SSTSAMTrackV052(config, cfg, initialize_pretrained=False)
    restored.load_state_dict(torch.load(stream, map_location='cpu', weights_only=True), strict=True)
    if restored.sam_prior is not None or any('sam_' in key for key in restored.state_dict()):
        raise AssertionError('SAM parameter or module found after strict checkpoint restore')
    restored.cuda().eval()
    root = Path(os.environ.get('SST_HOT2023_TRAIN_ROOT',
        '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/training'))
    sequence_dir = root / 'HSI-RedNIR'
    names = sorted(p.name for p in sequence_dir.iterdir()
                   if p.is_dir() and (p / 'groundtruth_rect.txt').is_file())
    sequences = HOT2023Native(sequence_dir, 'RedNIR', names).sequences
    sequence = next(s for s in sequences if len(s.frames) >= 3 and
                    bool((s.boxes_xywh[0, 2:] > 0).all()))
    tracker = OnlineTracker(restored, device='cuda:0')
    with torch.inference_mode():
        tracker.initialize(sequence.frame(0), sequence.boxes_xywh[0].tolist(), domain=0)
        predictions = [tracker.track(sequence.frame(i), domain=0) for i in (1, 2)]
    if not all(len(p['target_bbox']) == 4 and
               all(float('-inf') < float(x) < float('inf') for x in p['target_bbox'])
               for p in predictions):
        raise AssertionError('online prediction is invalid')
    print('R0C_ONLINE_RESULT ' + json.dumps({
        'status': 'PASS', 'sequence': sequence.name, 'frames': 2,
        'checkpoint_roundtrip': 'strict', 'sam2_disabled': True,
        'predicted_boxes': [p['target_bbox'] for p in predictions],
        'gpu': torch.cuda.get_device_name(0),
    }))


if __name__ == '__main__':
    main()
