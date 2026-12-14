"""One real HOT2023 v0.6.1 update with gradients and frozen checks."""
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
from sst_samtrack_v061.config import model_config_from_cfg
from sst_samtrack_v061.model import SSTSAMTrackV061
from sst_samtrack_v06.pretrained import load_aqatrack_hivit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, choices=(1, 2, 4), default=1)
    parser.add_argument('--config', default='experiments/sst_samtrack/v061_e2_top12_legacy2_b1.yaml')
    parser.add_argument('--cg-weight', type=float)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for real P1 verification')
    torch.set_num_threads(2)
    cfg = deepcopy(base_cfg)
    update_config_from_file(args.config, cfg)
    if args.cg_weight is not None:
        cfg.MODEL.V061.CG_WEIGHT = args.cg_weight
    cfg.TRAIN.BATCH_SIZE = args.batch
    cfg.TRAIN.NUM_WORKER = 0
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = args.batch
    settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1)
    update_settings(settings, cfg)
    loader, val = build_dataloaders(cfg, settings)
    if val is not None or [len(d) for d in loader.dataset.datasets] != [15, 54, 40]:
        raise ValueError('official full training protocol mismatch')
    model = SSTSAMTrackV061(model_config_from_cfg(cfg), cfg, initialize_pretrained=True)
    aq = load_aqatrack_hivit(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
    vi = load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    model.cuda().train()
    bssa_diagnostics = [{} for _ in model.bssa_stages]
    hooks = []
    for stage_index, stage in enumerate(model.bssa_stages):
        for source, projection, ffn in (
                ('visual', stage.visual_out, stage.v_ffn),
                ('spectral', stage.spectral_out, stage.s_ffn),
                ('sam', stage.sam_out, stage.a_ffn)):
            def record_projection(_module, _inputs, output, index=stage_index, key=source):
                bssa_diagnostics[index][key + '_attention_projection_norm'] = float(output.detach().norm())
            def record_ffn(_module, _inputs, output, index=stage_index, key=source):
                bssa_diagnostics[index][key + '_ffn_residual_norm'] = float(output.detach().norm())
            hooks.append(projection.register_forward_hook(record_projection))
            hooks.append(ffn.register_forward_hook(record_ffn))
        def record_stage(_module, inputs, outputs, index=stage_index):
            for key, before, after in zip(('visual', 'spectral', 'sam'), inputs[:3], outputs):
                base = float(before.detach().norm())
                bssa_diagnostics[index][key + '_input_norm'] = base
                bssa_diagnostics[index][key + '_update_ratio'] = float(
                    (after.detach() - before.detach()).norm()) / max(base, 1e-8)
        hooks.append(stage.register_forward_hook(record_stage))
    actor = SSTSAMTrackActor(model,
        {'giou': giou_loss, 'l1': l1_loss, 'focal': FocalLoss()},
        {'giou': 2.0, 'l1': 5.0, 'focal': 1.0}, settings, cfg)
    optimizer, _ = get_optimizer_scheduler(model, cfg)
    sample = next(iter(loader)).to('cuda')
    probe = next(parameter for parameter in model.usstd.parameters() if parameter.requires_grad)
    before = probe.detach().clone()
    head_before = model.head.score.weight.detach().clone()
    frozen = model.hivit.backbone.pos_embed_x.detach().clone()
    frozen_vit = model.spectral_vit.blocks[0].attn.qkv.weight.detach().clone()
    frozen_sam = next(model.sam_prior.trunk.parameters()).detach().clone()
    torch.cuda.reset_peak_memory_stats()
    loss, stats = actor(sample)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite v0.6.1 loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for hook in hooks:
        hook.remove()
    for index, stage in enumerate(model.bssa_stages):
        bssa_diagnostics[index]['scale_values'] = [float(stage.scale_v.detach()),
                                                     float(stage.scale_s.detach()),
                                                     float(stage.scale_a.detach())]
        bssa_diagnostics[index]['gradient_norm'] = float(torch.sqrt(sum(
            p.grad.detach().square().sum() for p in stage.parameters()
            if p.grad is not None)))
    modules = [('tcsa', model.tcsa), ('usstd', model.usstd), ('head', model.head),
               ('bssa_stages', model.bssa_stages), ('cstp', model.cstp)]
    gradients = {name: any(p.grad is not None and torch.isfinite(p.grad).all().item() and
                                p.grad.abs().sum().item() > 0 for p in module.parameters() if p.requires_grad)
                 for name, module in modules}
    gradients['nsra_correlation'] = (model.nsra.mhsa.in_proj_weight.grad is not None and
                                    model.nsra.mhsa.in_proj_weight.grad.abs().sum().item() > 0)
    gradients['nsra_projection'] = any(p.grad is not None and p.grad.abs().sum().item() > 0
                                        for p in model.nsra.projections.parameters())
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.GRAD_CLIP_NORM)
    optimizer.step()
    torch.cuda.synchronize()
    result = dict(python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
                  visible=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu=torch.cuda.get_device_name(0),
                  batch=args.batch, searches=settings.num_search, num_bands=sample['num_bands'].tolist(),
                  cg_weight=cfg.MODEL.V061.CG_WEIGHT, decoder=cfg.MODEL.V061.DECODER_MODE,
                  cstp=cfg.MODEL.V061.CSTP_MODE,
                  loss=float(loss.detach()), stats=stats, gradients=gradients,
                  bssa_diagnostics=bssa_diagnostics,
                  usstd_updated=not torch.equal(before, probe),
                  head_updated=not torch.equal(head_before, model.head.score.weight),
                  frozen_hivit_unchanged=torch.equal(frozen, model.hivit.backbone.pos_embed_x),
                  frozen_vipt_unchanged=torch.equal(frozen_vit, model.spectral_vit.blocks[0].attn.qkv.weight),
                  frozen_sam_unchanged=torch.equal(frozen_sam, next(model.sam_prior.trunk.parameters())),
                  aq_keys=aq['loaded_keys'], vipt_keys=vi['loaded_keys'],
                  peak_mib=round(torch.cuda.max_memory_allocated() / 2**20))
    print('V061_REAL_RESULT ' + json.dumps(result), flush=True)
    if (not all(gradients.values()) or not result['usstd_updated'] or not result['head_updated'] or
            not result['frozen_hivit_unchanged'] or not result['frozen_vipt_unchanged'] or
            not result['frozen_sam_unchanged']):
        raise AssertionError('v0.6.1 gradient/update/frozen gate failed')


if __name__ == '__main__':
    main()
