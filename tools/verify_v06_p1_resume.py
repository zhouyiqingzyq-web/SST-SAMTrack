"""Resume the P1 Pilot Trainer checkpoint, then execute another real epoch."""
import json
import argparse
import os
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn.functional import l1_loss
from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from lib.train.base_functions import update_settings, build_dataloaders, get_optimizer_scheduler
from lib.train.actors.sst_samtrack import SSTSAMTrackActor
from lib.train.trainers import LTRTrainer
from lib.utils.box_ops import giou_loss
from lib.utils.focal_loss import FocalLoss
from sst_samtrack_v06.config import model_config_from_cfg
from sst_samtrack_v06.model import SSTSAMTrackV06


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='v06_p1_usstd_hot2023_pilot_b4')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for actual optimizer resume')
    torch.set_num_threads(2)
    cfg = deepcopy(base_cfg)
    update_config_from_file('experiments/sst_samtrack/' + args.config + '.yaml', cfg)
    checkpoint = (Path('output') / args.config / 'checkpoints/train/sst_samtrack' /
                  args.config / 'SSTSAMTrackV06_ep0001.pth.tar').resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='v06_resume_', dir='/tmp') as root:
        settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1,
                                   save_dir=root, project_path='train/sst_samtrack/v06_resume_probe',
                                   use_wandb=False, use_gpu=True, device=torch.device('cuda:0'),
                                   log_file=str(Path(root) / 'resume.log'),
                                   env=SimpleNamespace(workspace_dir=root, tensorboard_dir=root))
        update_settings(settings, cfg)
        loader, val = build_dataloaders(cfg, settings)
        if val is not None:
            raise AssertionError('official validation entered train loader')
        model = SSTSAMTrackV06(model_config_from_cfg(cfg), cfg, initialize_pretrained=False).cuda()
        actor = SSTSAMTrackActor(model,
            {'giou': giou_loss, 'l1': l1_loss, 'focal': FocalLoss()},
            {'giou': 2., 'l1': 5., 'focal': 1.}, settings, cfg)
        optimizer, scheduler = get_optimizer_scheduler(model, cfg)
        trainer = LTRTrainer(actor, [loader], optimizer, settings, scheduler, use_amp=False)
        trainer.load_checkpoint(str(checkpoint))
        if trainer.epoch != 1 or trainer.global_step != 50:
            raise AssertionError('Pilot epoch/global step restore mismatch')
        tensors = [v for state in trainer.optimizer.state.values() for v in state.values()
                   if isinstance(v, torch.Tensor) and v.numel() > 1]
        if not tensors or not all(value.device.type == 'cuda' for value in tensors):
            raise AssertionError('optimizer state did not restore to GPU')
        before = model.head.score.weight.detach().clone()
        trainer.epoch = 2
        trainer.train_epoch()
        torch.cuda.synchronize()
        changed = not torch.equal(before, model.head.score.weight)
        if trainer.global_step != 100 or not changed:
            raise AssertionError('continued Trainer updates did not advance')
        print('V06_RESUME_RESULT ' + json.dumps(dict(
            python=sys.executable, gpu=torch.cuda.get_device_name(0),
            visible=os.environ.get('CUDA_VISIBLE_DEVICES'), checkpoint=str(checkpoint),
            restored_step=50, continued_step=trainer.global_step,
            optimizer_cuda=True, head_updated=changed, val_loader=None)))


if __name__ == '__main__':
    main()
