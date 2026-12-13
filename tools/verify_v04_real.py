"""One real HOT2023 batch through inherited sampler, actor and optimizer on CUDA."""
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
from sst_samtrack_v04.config import model_config_from_cfg
from sst_samtrack_v04.model import SSTSAMTrackV04


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--batch', type=int, default=1)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('real v0.4 CUDA test requires a visible GPU')
    cfg = deepcopy(base_cfg)
    update_config_from_file(args.config, cfg)
    cfg.TRAIN.BATCH_SIZE = args.batch
    settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1)
    update_settings(settings, cfg)
    torch.set_num_threads(2)
    loader, _ = build_dataloaders(cfg, settings)
    model = SSTSAMTrackV04(model_config_from_cfg(cfg), cfg, initialize_pretrained=True)
    aq = load_aqatrack(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
    vi = load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    model.cuda().train()
    actor = SSTSAMTrackActor(model,
        {'giou': giou_loss, 'l1': l1_loss, 'focal': FocalLoss()},
        {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1.0},
        settings, cfg)
    optimizer, _ = get_optimizer_scheduler(model, cfg)
    sample = next(iter(loader)).to('cuda')
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    loss, stats = actor(sample)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite real localization loss')
    optimizer.zero_grad()
    loss.backward()
    gradients = {}
    for name, module in [('tcsa', model.tcsa), ('bssi', model.prompts),
                         ('vit_input', model.spectral_vit.input_map),
                         ('sam_adapter', model.sam_injection),
                         ('sctm', model.query_temporal), ('head', model.head)]:
        gradients[name] = any(p.grad is not None and torch.isfinite(p.grad).all().item()
                              and p.grad.abs().sum().item() > 0
                              for p in module.parameters() if p.requires_grad)
    if model.scfa is not None:
        gradients['scfa'] = all(p.grad is not None and torch.isfinite(p.grad).all().item()
                                and p.grad.abs().sum().item() > 0 for p in model.scfa.parameters())
    scfa_grad_norms = ({name: float(param.grad.float().norm()) if param.grad is not None else None
                        for name, param in model.scfa.named_parameters()}
                       if model.scfa is not None else None)
    frozen = model.hivit.backbone.pos_embed_x.detach().clone()
    frozen_vit = model.spectral_vit.blocks[0].attn.qkv.weight.detach().clone()
    frozen_sam = next(model.sam_prior.trunk.parameters()).detach().clone()
    trainable = model.head.predictor.conv5_ctr.weight.detach().clone()
    scfa_before = ({name: param.detach().clone() for name, param in model.scfa.named_parameters()}
                   if model.scfa is not None else None)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.GRAD_CLIP_NORM)
    optimizer.step()
    torch.cuda.synchronize()
    print('V04_REAL_RESULT ' + json.dumps({
        'python': sys.executable, 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'visible': os.environ.get('CUDA_VISIBLE_DEVICES'), 'gpu': torch.cuda.get_device_name(0),
        'batch': args.batch, 'searches': settings.num_search,
        'domain_ids': sample['domain_id'].tolist(), 'num_bands': sample['num_bands'].tolist(),
        'loss': float(loss.detach()), 'stats': stats, 'gradients': gradients,
        'scfa_grad_norms': scfa_grad_norms,
        'scfa_parameter_delta_l1': ({name: float((param.detach() - scfa_before[name]).abs().sum())
                                     for name, param in model.scfa.named_parameters()}
                                    if model.scfa is not None else None),
        'frozen_unchanged': torch.equal(frozen, model.hivit.backbone.pos_embed_x),
        'frozen_vit_unchanged': torch.equal(frozen_vit, model.spectral_vit.blocks[0].attn.qkv.weight),
        'frozen_sam_unchanged': torch.equal(frozen_sam, next(model.sam_prior.trunk.parameters())),
        'head_updated': not torch.equal(trainable, model.head.predictor.conv5_ctr.weight),
        'aq_keys': aq['loaded_keys'], 'vipt_keys': vi['loaded_keys'],
        'elapsed_s': time.monotonic() - start,
        'peak_mib': round(torch.cuda.max_memory_allocated() / 2**20)}))


if __name__ == '__main__':
    main()
