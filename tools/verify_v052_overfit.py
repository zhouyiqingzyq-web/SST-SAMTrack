"""One fixed official-training sample, 100 updates; optimization connectivity only."""
import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.nn.functional import l1_loss

from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from lib.train.base_functions import update_settings, build_dataloaders, get_optimizer_scheduler
from lib.train.actors.sst_samtrack import SSTSAMTrackActor
from lib.utils.box_ops import giou_loss
from lib.utils.focal_loss import FocalLoss
from sst_samtrack_v03.pretrained import load_aqatrack
from sst_samtrack_v04.spectral_vit import load_vipt_blocks
from sst_samtrack_v052.config import model_config_from_cfg
from sst_samtrack_v052.model import SSTSAMTrackV052


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='experiments/sst_samtrack/v052_r1b_hot2023_full_b4.yaml')
    parser.add_argument('--steps', type=int, default=100)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.steps < 2:
        raise ValueError('CUDA and at least two updates required')
    torch.manual_seed(251)
    torch.set_num_threads(2)
    cfg = deepcopy(base_cfg)
    update_config_from_file(args.config, cfg)
    cfg.TRAIN.BATCH_SIZE = 1
    cfg.TRAIN.NUM_WORKER = 0
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = 1
    settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1)
    update_settings(settings, cfg)
    loader, validation = build_dataloaders(cfg, settings)
    if validation is not None:
        raise AssertionError('training-only pilot unexpectedly built validation loader')
    sample = next(iter(loader)).to('cuda')
    model = SSTSAMTrackV052(model_config_from_cfg(cfg), cfg, initialize_pretrained=True)
    aq = load_aqatrack(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
    vi = load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    model.cuda().train()
    actor = SSTSAMTrackActor(model,
        {'giou': giou_loss, 'l1': l1_loss, 'focal': FocalLoss()},
        {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1.0},
        settings, cfg)
    optimizer, _ = get_optimizer_scheduler(model, cfg)
    losses = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = actor(sample)
        if not torch.isfinite(loss):
            raise ValueError(f'nonfinite fixed-sample loss at step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.GRAD_CLIP_NORM)
        optimizer.step()
        losses.append(float(loss.detach()))
    torch.cuda.synchronize()
    window = min(10, args.steps // 2)
    first = sum(losses[:window]) / window
    last = sum(losses[-window:]) / window
    result = {'status': 'PASS' if last < first else 'FAIL',
              'purpose': 'fixed-sample optimization connectivity, not generalization',
              'config': args.config, 'steps': args.steps,
              'domain_id': sample['domain_id'].tolist(),
              'num_bands': sample['num_bands'].tolist(),
              'first_window_loss': first, 'last_window_loss': last,
              'loss_reduction_fraction': (first - last) / first,
              'peak_mib': round(torch.cuda.max_memory_allocated() / 2**20),
              'aq_keys': aq['loaded_keys'], 'vipt_keys': vi['loaded_keys'],
              'visible': os.getenv('CUDA_VISIBLE_DEVICES')}
    print('V052_OVERFIT_RESULT ' + json.dumps(result))
    if result['status'] != 'PASS':
        raise AssertionError('fixed-sample loss did not decrease')


if __name__ == '__main__':
    main()
