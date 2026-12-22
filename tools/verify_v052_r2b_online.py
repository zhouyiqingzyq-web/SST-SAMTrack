"""Real R2b paired-view joint/online equality and causal online smoke."""
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from lib.train.base_functions import build_dataloaders, update_settings
from lib.train.dataset.hot2023_native import HOT2023Native
from sst_samtrack.online import OnlineTracker
from sst_samtrack_v03.pretrained import load_aqatrack
from sst_samtrack_v04.spectral_vit import load_vipt_blocks
from sst_samtrack_v052.config import model_config_from_cfg
from sst_samtrack_v052.model import SSTSAMTrackV052


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('R2b online check requires CUDA')
    torch.set_num_threads(2)
    cfg = deepcopy(base_cfg)
    update_config_from_file('experiments/sst_samtrack/v052_r2b_hot2023_full_b4.yaml', cfg)
    cfg.TRAIN.BATCH_SIZE = 1
    cfg.TRAIN.NUM_WORKER = 0
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = 1
    settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1)
    update_settings(settings, cfg)
    loader, val = build_dataloaders(cfg, settings)
    if val is not None:
        raise AssertionError('R2b training must not build a validation loader')
    sample = next(iter(loader)).to('cuda')
    model = SSTSAMTrackV052(model_config_from_cfg(cfg), cfg, initialize_pretrained=True)
    load_aqatrack(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
    load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    model.cuda().eval()
    z = sample['template_images'][0]
    local = sample['search_images'].permute(1, 0, 2, 3, 4)
    wide = sample['search_context_images'].permute(1, 0, 2, 3, 4)
    ids = sample['search_frame_ids'].permute(1, 0).long()
    mask = sample['band_mask'].squeeze(0).bool()
    domain = sample['domain_id'].squeeze(0).long()
    le = sample['search_local_extent'].permute(1, 0, 2)
    we = sample['search_context_extent'].permute(1, 0, 2)
    lv = ~sample['search_att'].permute(1, 0, 2, 3).bool()
    wv = ~sample['search_context_att'].permute(1, 0, 2, 3).bool()
    lf = sample['search_local_flipped'].permute(1, 0).bool()
    wf = sample['search_context_flipped'].permute(1, 0).bool()
    with torch.inference_mode():
        joint = model(z, local, band_mask=mask, domain=domain, frame_ids=ids,
                      context_searches=wide, local_extents=le,
                      context_extents=we, local_valid=lv, context_valid=wv,
                      local_flipped=lf, context_flipped=wf)
        state, history = model.encode_template(z, band_mask=mask, domain=domain)
        errors = {}
        for slot in range(local.shape[1]):
            step, context = model.forward_step(
                local[:, slot], state, history, mask, domain, ids[:, slot],
                context_search=wide[:, slot], local_extent=le[:, slot],
                context_extent=we[:, slot], local_valid=lv[:, slot],
                context_valid=wv[:, slot], local_flipped=lf[:, slot],
                context_flipped=wf[:, slot])
            for key in ('score_map', 'size_map', 'offset_map',
                        'pred_boxes', 'spectral_response'):
                errors[f'{slot}:{key}'] = float((step[key] - joint[slot][key]).abs().max())
            history = model.append_history(history, context, None, None,
                                           ids[:, slot], detach=True)
    max_error = max(errors.values())
    if max_error > 5e-3:
        raise AssertionError(f'R2b joint/online mismatch: {errors}')
    root = Path(os.environ.get('SST_HOT2023_TRAIN_ROOT',
        '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/training'))
    sequence = HOT2023Native(root / 'HSI-NIR', 'NIR', ['car17']).sequences[0]
    if not bool((sequence.boxes_xywh[0, 2:] > 0).all()):
        raise ValueError('selected training sequence cannot initialize')
    tracker = OnlineTracker(model, device='cuda:0')
    tracker.initialize(sequence.frame(0), sequence.boxes_xywh[0].tolist(), domain=2)
    results = [tracker.track(sequence.frame(index), domain=2) for index in (1, 2)]
    if any(not all(torch.isfinite(torch.tensor(item['target_bbox'])))
           for item in results):
        raise AssertionError('R2b produced nonfinite online box')
    print('V052_R2B_ONLINE ' + json.dumps({
        'status': 'PASS', 'gpu': torch.cuda.get_device_name(0),
        'visible': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'joint_online_max_abs': max_error, 'joint_online_differences': errors,
        'sample_domain': domain.tolist(), 'sample_frame_ids': ids.tolist(),
        'online_sequence': 'NIR/car17', 'online_frames': 2,
        'online_boxes': [item['target_bbox'] for item in results],
        'scope': 'engineering smoke with untrained R2b fusion; no AUC'}))


if __name__ == '__main__':
    main()
