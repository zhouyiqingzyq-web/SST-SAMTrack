"""One real HOT2023 B1 P1 decoder update, with explicit GPU and frozen checks."""
import json
import argparse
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
from sst_samtrack_v04.spectral_vit import load_vipt_blocks
from sst_samtrack_v06.config import model_config_from_cfg
from sst_samtrack_v06.model import SSTSAMTrackV06
from sst_samtrack_v06.pretrained import load_aqatrack_hivit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, choices=(1, 2, 4), default=1)
    parser.add_argument('--config', default='experiments/sst_samtrack/v06_p1_usstd_hot2023_b1.yaml')
    parser.add_argument('--cg-weight', type=float)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for real P1 verification')
    torch.set_num_threads(2)
    cfg = deepcopy(base_cfg)
    update_config_from_file(args.config, cfg)
    if args.cg_weight is not None:
        cfg.MODEL.V06.CG_WEIGHT = args.cg_weight
    cfg.TRAIN.BATCH_SIZE = args.batch
    cfg.TRAIN.NUM_WORKER = 0
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = args.batch
    settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1)
    update_settings(settings, cfg)
    loader, val = build_dataloaders(cfg, settings)
    if val is not None or [len(d) for d in loader.dataset.datasets] != [15, 54, 40]:
        raise ValueError('official full training protocol mismatch')
    model = SSTSAMTrackV06(model_config_from_cfg(cfg), cfg, initialize_pretrained=True)
    aq = load_aqatrack_hivit(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
    vi = load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    model.cuda().train()
    actor = SSTSAMTrackActor(model,
        {'giou': giou_loss, 'l1': l1_loss, 'focal': FocalLoss()},
        {'giou': 2.0, 'l1': 5.0, 'focal': 1.0}, settings, cfg)
    optimizer, _ = get_optimizer_scheduler(model, cfg)
    sample = next(iter(loader)).to('cuda')
    before = model.usstd.visual[1].weight.detach().clone()
    head_before = model.head.score.weight.detach().clone()
    frozen = model.hivit.backbone.pos_embed_x.detach().clone()
    frozen_vit = model.spectral_vit.blocks[0].attn.qkv.weight.detach().clone()
    frozen_sam = next(model.sam_prior.trunk.parameters()).detach().clone()
    torch.cuda.reset_peak_memory_stats()
    loss, stats = actor(sample)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite v0.6 P1 loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    modules = [('tcsa', model.tcsa), ('usstd', model.usstd), ('head', model.head)]
    modules.append(('bssa_stages', model.bssa_stages) if cfg.MODEL.V06.STAGE in ('p3_bssa', 'p4_cstp', 'full')
                   else ('prompts', model.prompts))
    if cfg.MODEL.V06.STAGE in ('p4_cstp', 'full'):
        modules.append(('cstp', model.cstp))
    gradients = {name: any(p.grad is not None and torch.isfinite(p.grad).all().item() and
                                p.grad.abs().sum().item() > 0 for p in module.parameters() if p.requires_grad)
                 for name, module in modules}
    if cfg.MODEL.V06.STAGE in ('p2_nsra', 'p3_bssa', 'p4_cstp', 'full'):
        gradients['nsra_hivit'] = any(p.grad is not None and p.grad.abs().sum().item() > 0
                                       for p in model.nsra.hivit.parameters())
        gradients['nsra_sam'] = any(p.grad is not None and p.grad.abs().sum().item() > 0
                                     for p in model.nsra.sam.parameters())
    if cfg.MODEL.V06.STAGE == 'full':
        gradients['bssa_band_identity'] = any(
            stage.band_embed.weight.grad is not None and stage.band_embed.weight.grad.abs().sum().item() > 0
            for stage in model.bssa_stages)
        gradients['usstd_band_identity'] = (model.usstd.band_embed.weight.grad is not None and
                                            model.usstd.band_embed.weight.grad.abs().sum().item() > 0)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.GRAD_CLIP_NORM)
    optimizer.step()
    torch.cuda.synchronize()
    result = dict(python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
                  visible=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu=torch.cuda.get_device_name(0),
                  batch=args.batch, searches=settings.num_search, num_bands=sample['num_bands'].tolist(),
                  cg_weight=cfg.MODEL.V06.CG_WEIGHT,
                  loss=float(loss.detach()), stats=stats, gradients=gradients,
                  usstd_updated=not torch.equal(before, model.usstd.visual[1].weight),
                  head_updated=not torch.equal(head_before, model.head.score.weight),
                  frozen_hivit_unchanged=torch.equal(frozen, model.hivit.backbone.pos_embed_x),
                  frozen_vipt_unchanged=torch.equal(frozen_vit, model.spectral_vit.blocks[0].attn.qkv.weight),
                  frozen_sam_unchanged=torch.equal(frozen_sam, next(model.sam_prior.trunk.parameters())),
                  aq_keys=aq['loaded_keys'], vipt_keys=vi['loaded_keys'],
                  peak_mib=round(torch.cuda.max_memory_allocated() / 2**20))
    print('V06_P1_REAL_RESULT ' + json.dumps(result), flush=True)
    if (not all(gradients.values()) or not result['usstd_updated'] or not result['head_updated'] or
            not result['frozen_hivit_unchanged'] or not result['frozen_vipt_unchanged'] or
            not result['frozen_sam_unchanged']):
        raise AssertionError('v0.6 P1 gradient/update/frozen gate failed')


if __name__ == '__main__':
    main()
