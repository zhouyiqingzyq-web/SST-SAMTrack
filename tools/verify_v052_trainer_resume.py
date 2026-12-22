"""Real v0.5.2 checkpoint, optimizer and coverage restore after one GPU step."""
import gc
import json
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
from sst_samtrack_v03.pretrained import load_aqatrack
from sst_samtrack_v04.spectral_vit import load_vipt_blocks
from sst_samtrack_v052.config import model_config_from_cfg
from sst_samtrack_v052.model import SSTSAMTrackV052


def make_trainer(cfg, settings, loader, pretrained):
    model = SSTSAMTrackV052(model_config_from_cfg(cfg), cfg, initialize_pretrained=pretrained)
    if pretrained:
        load_aqatrack(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
        load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    model.cuda()
    actor = SSTSAMTrackActor(model,
        {'giou': giou_loss, 'l1': l1_loss, 'focal': FocalLoss()},
        {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1.0},
        settings, cfg)
    optimizer, scheduler = get_optimizer_scheduler(model, cfg)
    trainer = LTRTrainer(actor, [loader], optimizer, settings, scheduler, use_amp=False)
    return trainer


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for trainer resume')
    cfg = deepcopy(base_cfg)
    update_config_from_file(sys.argv[1], cfg)
    cfg.TRAIN.BATCH_SIZE = 1
    cfg.TRAIN.NUM_WORKER = 0
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = 1
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='v052_trainer_', dir='/tmp') as root:
        settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1,
                                   save_dir=root, project_path='train/sst_samtrack/v052_resume_probe',
                                   use_wandb=False, use_gpu=True, device=torch.device('cuda:0'),
                                   log_file=str(Path(root) / 'resume.log'),
                                   env=SimpleNamespace(workspace_dir=root, tensorboard_dir=root))
        update_settings(settings, cfg)
        loader, val = build_dataloaders(cfg, settings)
        if val is not None:
            raise AssertionError('train-only loader constructed validation')
        trainer = make_trainer(cfg, settings, loader, True)
        trainer.epoch = 1
        trainer.train_epoch()
        trainer.lr_scheduler.step()
        trainer.save_checkpoint()
        step = trainer.global_step
        before = trainer.actor.net.head.predictor.conv5_ctr.weight.detach().cpu().clone()
        checkpoint = Path(root) / 'checkpoints/train/sst_samtrack/v052_resume_probe/SSTSAMTrackV052_ep0001.pth.tar'
        if not checkpoint.is_file() or not Path(str(checkpoint) + '.sha256').is_file():
            raise AssertionError('trainer checkpoint or digest missing')
        coverage_before = trainer.v052_coverage.state_dict()
        size = checkpoint.stat().st_size
        del trainer
        gc.collect()
        torch.cuda.empty_cache()
        resumed = make_trainer(cfg, settings, loader, False)
        resumed.load_checkpoint(str(checkpoint))
        if resumed.epoch != 1 or resumed.global_step != step:
            raise AssertionError('epoch/global step not restored')
        if resumed.v052_coverage.state_dict() != coverage_before:
            raise AssertionError('coverage differs after checkpoint resume')
        if not torch.equal(resumed.actor.net.head.predictor.conv5_ctr.weight.cpu(), before):
            raise AssertionError('model parameter differs after strict resume')
        states = [v for state in resumed.optimizer.state.values() for v in state.values()
                  if isinstance(v, torch.Tensor) and v.numel() > 1]
        if not states or not all(value.device.type == 'cuda' for value in states):
            raise AssertionError('optimizer tensor state not on CUDA')
        resumed.epoch = 2
        resumed.train_epoch()
        if resumed.global_step != step + 1:
            raise AssertionError('continued step did not advance')
        if [entry['epoch'] for entry in resumed.v052_coverage.epochs] != [1, 2]:
            raise AssertionError('coverage epoch sequence differs after resume')
        changed = not torch.equal(resumed.actor.net.head.predictor.conv5_ctr.weight.cpu(), before)
        if not changed:
            raise AssertionError('continued optimizer step did not update head')
        print('V052_TRAINER_RESUME ' + json.dumps(dict(python=sys.executable,
              gpu=torch.cuda.get_device_name(0), visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
              checkpoint_bytes=size, initial_global_step=step,
              resumed_global_step=resumed.global_step, optimizer_cuda=True,
              head_updated_after_resume=changed, coverage_epochs=[1, 2],
              coverage_first_checkpoint_equal=True, val_loader=None)))


if __name__ == '__main__':
    main()
