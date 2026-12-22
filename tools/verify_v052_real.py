"""One real HOT2023 GPU update for a chosen v0.5.2 experimental config."""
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
    parser.add_argument('--config', required=True, help='existing YAML path')
    parser.add_argument('--batch', type=int, default=1)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('v0.5.2 real verification requires CUDA')
    cfg = deepcopy(base_cfg)
    update_config_from_file(args.config, cfg)
    if not cfg.MODEL.V052.ENABLED or not cfg.TRAIN.TRAIN_ONLY:
        raise ValueError('v0.5.2 official train config required')
    cfg.TRAIN.BATCH_SIZE = args.batch
    cfg.TRAIN.NUM_WORKER = 0
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = args.batch
    settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1)
    update_settings(settings, cfg)
    torch.set_num_threads(2)
    loader, val = build_dataloaders(cfg, settings)
    if val is not None or [len(d) for d in loader.dataset.datasets] != [15, 54, 40]:
        raise ValueError('official HOT2023 train protocol failed')
    model = SSTSAMTrackV052(model_config_from_cfg(cfg), cfg, initialize_pretrained=True)
    aq = load_aqatrack(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
    vi = load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    model.cuda().train()
    actor = SSTSAMTrackActor(model,
        {'giou': giou_loss, 'l1': l1_loss, 'focal': FocalLoss()},
        {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1.0},
        settings, cfg)
    optimizer, _ = get_optimizer_scheduler(model, cfg)
    sample = next(iter(loader)).to('cuda')
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    optimized = {id(p) for group in optimizer.param_groups for p in group['params']}
    if {id(p) for _, p in trainable} != optimized:
        raise ValueError('optimizer does not match trainable parameter set')
    selected = {name: p.detach().clone() for name, p in trainable}
    frozen_hivit = model.hivit.backbone.pos_embed_x.detach().clone()
    frozen_vit = model.spectral_vit.blocks[0].attn.qkv.weight.detach().clone()
    frozen_sam = (next(model.sam_prior.trunk.parameters()).detach().clone()
                  if model.sam_prior is not None else None)
    torch.cuda.reset_peak_memory_stats()
    loss, stats = actor(sample)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite real v0.5.2 loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    prefixes = ('tcsa.', 'prompts.', 'group_decoder.', 'dual_view_fusion.',
                'pair_selector.', 'spectral_matcher.',
                'sam_content.', 'usstd.', 'head.')
    gradients = {prefix: any(p.grad is not None and torch.isfinite(p.grad).all().item()
                             and p.grad.abs().sum().item() > 0
                             for name, p in trainable if name.startswith(prefix))
                 for prefix in prefixes if any(name.startswith(prefix) for name, _ in trainable)}
    missing_grad = [name for name, p in trainable if p.grad is None]
    zero_grad = [name for name, p in trainable if p.grad is not None and
                 not bool(torch.count_nonzero(p.grad).item())]
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.GRAD_CLIP_NORM)
    optimizer.step()
    changed = {prefix: sum(not torch.equal(p, selected[name]) for name, p in trainable
                           if name in selected and name.startswith(prefix))
               for prefix in prefixes}
    torch.cuda.synchronize()
    result = {'status': 'PASS', 'config': args.config, 'python': sys.executable,
              'gpu': torch.cuda.get_device_name(0), 'visible': os.getenv('CUDA_VISIBLE_DEVICES'),
              'batch': args.batch, 'searches': settings.num_search,
              'domain_ids': sample['domain_id'].tolist(),
              'num_bands': sample['num_bands'].tolist(),
              'loss': float(loss.detach()), 'stats': stats, 'gradients': gradients,
              'missing_grad_tensors': len(missing_grad),
              'zero_grad_tensors': len(zero_grad),
              'missing_grad_names': missing_grad,
              'updated_by_prefix': changed, 'trainable_tensors': len(trainable),
              'frozen_hivit_unchanged': torch.equal(frozen_hivit, model.hivit.backbone.pos_embed_x),
              'frozen_vit_unchanged': torch.equal(frozen_vit, model.spectral_vit.blocks[0].attn.qkv.weight),
              'frozen_sam_unchanged': (torch.equal(frozen_sam, next(model.sam_prior.trunk.parameters()))
                                       if frozen_sam is not None else None),
              'sam2_disabled': model.sam_prior is None and model.sam_injection is None and
                               not any('sam_prior' in name or 'sam_injection' in name
                                       for name in model.state_dict()),
              'aq_keys': aq['loaded_keys'], 'vipt_keys': vi['loaded_keys'],
              'peak_mib': round(torch.cuda.max_memory_allocated() / 2**20)}
    if not all(result[name] for name in ('frozen_hivit_unchanged', 'frozen_vit_unchanged')) or (
            frozen_sam is not None and not result['frozen_sam_unchanged']):
        raise AssertionError('a pretrained frozen backbone parameter changed')
    if not model.config.sam_enabled and not result['sam2_disabled']:
        raise AssertionError('R0c unexpectedly includes SAM2')
    print('V052_REAL_RESULT ' + json.dumps(result))


if __name__ == '__main__':
    main()
