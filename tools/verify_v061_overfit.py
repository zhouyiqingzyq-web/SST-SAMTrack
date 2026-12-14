"""100 updates on one fixed processed official-training sample, inherited Actor/loss."""
import json
import argparse
import os
import sys
import time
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
from sst_samtrack_v06.pretrained import load_aqatrack_hivit
from sst_samtrack_v04.spectral_vit import load_vipt_blocks
from sst_samtrack_v061.config import model_config_from_cfg
from sst_samtrack_v061.model import SSTSAMTrackV061


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='v061_e6_top12_progressive6_agg_b1')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    cfg = deepcopy(base_cfg)
    update_config_from_file('experiments/sst_samtrack/' + args.config + '.yaml', cfg)
    cfg.TRAIN.BATCH_SIZE = 1
    cfg.TRAIN.NUM_WORKER = 0
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = 1
    settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1)
    update_settings(settings, cfg)
    torch.set_num_threads(2)
    loader, val = build_dataloaders(cfg, settings)
    assert val is None
    sample = next(iter(loader)).to('cuda')
    model = SSTSAMTrackV061(model_config_from_cfg(cfg), cfg, initialize_pretrained=True)
    load_aqatrack_hivit(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
    load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    model.cuda().train()
    actor = SSTSAMTrackActor(model,
        {'giou': giou_loss, 'l1': l1_loss, 'focal': FocalLoss()},
        {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1.0},
        settings, cfg)
    optimizer, _ = get_optimizer_scheduler(model, cfg)
    history = []
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, 101):
        optimizer.zero_grad(set_to_none=True)
        loss, status = actor(sample)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite fixed-sample loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.GRAD_CLIP_NORM)
        optimizer.step()
        record = dict(step=step, loss=status['Loss/total'], iou=status['IoU'],
                      giou=status['Loss/giou'], l1=status['Loss/l1'],
                      focal=status['Loss/location'])
        history.append(record)
        if step == 1 or step % 10 == 0:
            print('V061_OVERFIT_STEP ' + json.dumps(record), flush=True)
    torch.cuda.synchronize()
    print('V061_OVERFIT_RESULT ' + json.dumps(dict(python=sys.executable,
          gpu=torch.cuda.get_device_name(0), visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
          domain_id=sample['domain_id'].tolist(), frame_ids=sample['search_frame_ids'].tolist(),
          updates=100, first10_loss=sum(x['loss'] for x in history[:10])/10,
          last10_loss=sum(x['loss'] for x in history[-10:])/10,
          first10_iou=sum(x['iou'] for x in history[:10])/10,
          last10_iou=sum(x['iou'] for x in history[-10:])/10,
          elapsed_s=time.monotonic()-start,
          peak_mib=round(torch.cuda.max_memory_allocated()/2**20))))


if __name__ == '__main__':
    main()
