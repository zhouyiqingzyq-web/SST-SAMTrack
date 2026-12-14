"""One real inherited HOT2023 train step on an explicitly requested CUDA GPU."""
import argparse
import json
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
from sst_samtrack_v03.pretrained import load_aqatrack
from sst_samtrack_v04.spectral_vit import load_vipt_blocks
from sst_samtrack_v05.config import model_config_from_cfg
from sst_samtrack_v05.model import SSTSAMTrackV05


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--batch', type=int, default=1)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('v0.5 real verification requires CUDA; no CPU fallback')
    cfg = deepcopy(base_cfg)
    update_config_from_file(args.config, cfg)
    if not cfg.MODEL.V05.ENABLED or not cfg.TRAIN.TRAIN_ONLY:
        raise ValueError('v0.5 full training config required')
    cfg.TRAIN.BATCH_SIZE = args.batch
    cfg.TRAIN.NUM_WORKER = 0
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = args.batch
    settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1)
    update_settings(settings, cfg)
    torch.set_num_threads(2)
    loader, val = build_dataloaders(cfg, settings)
    if val is not None or [len(d) for d in loader.dataset.datasets] != [15, 54, 40]:
        raise ValueError('official full training protocol failed')
    model = SSTSAMTrackV05(model_config_from_cfg(cfg), cfg, initialize_pretrained=True)
    aq = load_aqatrack(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
    vi = load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    model.cuda().train()
    actor = SSTSAMTrackActor(model,
        {'giou': giou_loss, 'l1': l1_loss, 'focal': FocalLoss()},
        {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1.0},
        settings, cfg)
    optimizer, scheduler = get_optimizer_scheduler(model, cfg)
    sample = next(iter(loader)).to('cuda')
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
              if name.startswith(('prediction_fusion.', 'group_decoder.', 'late_fusion.',
                                  'template_group_gate.', 'spectral_matcher.', 'sam_late.'))
              and parameter.requires_grad}
    frozen = model.hivit.backbone.pos_embed_x.detach().clone()
    frozen_vit = model.spectral_vit.blocks[0].attn.qkv.weight.detach().clone()
    frozen_sam = next(model.sam_prior.trunk.parameters()).detach().clone()
    head = model.head.predictor.conv5_ctr.weight.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    loss, stats = actor(sample)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite real v0.5 loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradients = {name: any(p.grad is not None and torch.isfinite(p.grad).all().item()
                                and p.grad.abs().sum().item() > 0
                               for p in module.parameters() if p.requires_grad)
                 for name, module in [('tcsa', model.tcsa), ('bssi', model.prompts),
                                      ('prediction_fusion', model.prediction_fusion),
                                      ('head', model.head)]}
    for name in ('group_decoder', 'late_fusion', 'template_group_gate',
                 'spectral_matcher', 'sam_late'):
        module = getattr(model, name)
        if module is not None:
            gradients[name] = any(p.grad is not None and torch.isfinite(p.grad).all().item()
                                  and p.grad.abs().sum().item() > 0
                                  for p in module.parameters() if p.requires_grad)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.GRAD_CLIP_NORM)
    optimizer.step()
    scheduler.step()
    torch.cuda.synchronize()
    changed = {name: not torch.equal(parameter, before[name]) for name, parameter in
               model.named_parameters() if name in before}
    print('V05_REAL_RESULT ' + json.dumps({
        'python': sys.executable, 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'visible': os.environ.get('CUDA_VISIBLE_DEVICES'), 'gpu': torch.cuda.get_device_name(0),
        'batch': args.batch, 'searches': settings.num_search,
        'domain_ids': sample['domain_id'].tolist(), 'num_bands': sample['num_bands'].tolist(),
        'frame_ids': sample['search_frame_ids'].tolist(), 'loss': float(loss.detach()),
        'stats': stats, 'gradients': gradients, 'updated_parameters': sum(changed.values()),
        'frozen_hivit_unchanged': torch.equal(frozen, model.hivit.backbone.pos_embed_x),
        'frozen_vit_unchanged': torch.equal(frozen_vit, model.spectral_vit.blocks[0].attn.qkv.weight),
        'frozen_sam_unchanged': torch.equal(frozen_sam, next(model.sam_prior.trunk.parameters())),
        'head_updated': not torch.equal(head, model.head.predictor.conv5_ctr.weight),
        'aq_keys': aq['loaded_keys'], 'vipt_keys': vi['loaded_keys'],
        'elapsed_s': time.monotonic() - start,
        'peak_mib': round(torch.cuda.max_memory_allocated() / 2**20)}))


if __name__ == '__main__':
    main()
