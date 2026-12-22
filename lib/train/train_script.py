import os
# loss function related
from lib.utils.box_ops import giou_loss
from torch.nn.functional import l1_loss
from torch.nn import BCEWithLogitsLoss
# train pipeline related
from lib.train.trainers import LTRTrainer
# distributed training related
from torch.nn.parallel import DistributedDataParallel as DDP
# some more advanced functions
from .base_functions import *
# network related
from lib.models.csstrack import build_csstrack
# forward propagation related
from lib.train.actors import CSSTrackActor
from lib.train.actors.sst_samtrack import SSTSAMTrackActor
# for import modules
import importlib

from ..utils.focal_loss import FocalLoss
import torch.nn as nn
import torch

def freeze_model(model):
    for param in model.parameters():
        param.requires_grad = False
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()

    for param in model.box_head.parameters():
        param.requires_grad =False
    for m in model.box_head.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()

    for param in model.sstAttnFusion.parameters():
        param.requires_grad = True
    for m in model.sstAttnFusion.modules():
        if isinstance(m, nn.BatchNorm2d):
           m.train()

    for param in model.query_embed_new.parameters():
        param.requires_grad = True
    for m in model.query_embed_new.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.train()

    for param in model.bandSelection.parameters():
        param.requires_grad = True
    for m in model.bandSelection.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.train()

    return model

def check_keys(model, pretrained_state_dict):
    ckpt_keys = set(pretrained_state_dict.keys())
    model_keys = set(model.state_dict().keys())
    used_pretrained_keys = model_keys & ckpt_keys
    unused_pretrained_keys = ckpt_keys - model_keys
    missing_keys = model_keys - ckpt_keys
    # filter 'num_batches_tracked'
    missing_keys = [x for x in missing_keys
                    if not x.endswith('num_batches_tracked')]
    if len(missing_keys) > 0:
        print('[Warning] missing keys: {}'.format(missing_keys))
        print('missing keys:{}'.format(len(missing_keys)))
    if len(unused_pretrained_keys) > 0:
        print('[Warning] unused_pretrained_keys: {}'.format(
            unused_pretrained_keys))
        print('unused checkpoint keys:{}'.format(
            len(unused_pretrained_keys)))
    print('used keys:{}'.format(len(used_pretrained_keys)))
    assert len(used_pretrained_keys) > 0, \
        'load NONE from pretrained checkpoint'
    return True


def remove_prefix(state_dict, prefix):
    ''' Old style model is stored with all names of parameters
    share common prefix 'module.' '''
    print('remove prefix \'{}\''.format(prefix))
    f = lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
    return {f(key): value for key, value in state_dict.items()}


def load_pretrain(model, pretrained_path):
    print('load pretrained model from {}'.format(pretrained_path))
    device = torch.cuda.current_device()
    pretrained_dict = torch.load(pretrained_path,
        map_location=lambda storage, loc: storage.cuda(device))
    if "state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['state_dict'],
                                        'module.')
    else:
        pretrained_dict = remove_prefix(pretrained_dict, 'module.')

    try:
        check_keys(model, pretrained_dict)
    except:
        print('[Warning]: using pretrain as features.\
                Adding "features." as prefix')
        new_dict = {}
        for k, v in pretrained_dict.items():
            k = 'features.' + k
            new_dict[k] = v
        pretrained_dict = new_dict
        check_keys(model, pretrained_dict)
    model.load_state_dict(pretrained_dict, strict=False)
    return model

def run(settings):
    settings.description = 'Training script for STARK-S, STARK-ST stage1, and STARK-ST stage2'

    # update the default configs with config file
    if not os.path.exists(settings.cfg_file):
        raise ValueError("%s doesn't exist." % settings.cfg_file)
    config_module = importlib.import_module("lib.config.%s.config" % settings.script_name)
    cfg = config_module.cfg
    config_module.update_config_from_file(settings.cfg_file)
    if settings.local_rank in [-1, 0]:
        print("New configuration is shown below.")
        for key in cfg.keys():
            print("%s configuration:" % key, cfg[key])
            print('\n')

    # update settings based on cfg
    update_settings(settings, cfg)
    if settings.script_name == "sst_samtrack":
        settings.save_every_epoch = bool(cfg.TRAIN.SAVE_EVERY_EPOCH)

    # Record the training log
    log_dir = os.path.join(settings.save_dir, 'logs')
    if settings.local_rank in [-1, 0]:
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
    settings.log_file = os.path.join(log_dir, "%s-%s.log" % (settings.script_name, settings.config_name))

    # Build dataloaders
    loader_train, loader_val = build_dataloaders(cfg, settings)

    if "RepVGG" in cfg.MODEL.BACKBONE.TYPE or "swin" in cfg.MODEL.BACKBONE.TYPE or "LightTrack" in cfg.MODEL.BACKBONE.TYPE:
        cfg.ckpt_dir = settings.save_dir

    # Create network
    if settings.script_name == "csstrack":
        net = build_csstrack(cfg)
        net.load_state_dict(torch.load('./pretrained_models/AQATrack-ep150-full-256.pth.tar', map_location='cpu')['net'], strict=False)
        net = freeze_model(net)
    elif settings.script_name == "sst_samtrack":
        from pathlib import Path
        from lib.config.sst_samtrack.config import model_config_from_cfg
        from sst_samtrack.model import SSTSAMTrack
        from sst_samtrack.pretrained import load_from_cfg, model_config_from_resume
        checkpoint_dir = Path(settings.save_dir) / "checkpoints" / settings.project_path
        is_v03 = bool(cfg.MODEL.V03.ENABLED)
        is_v04 = bool(cfg.MODEL.V04.ENABLED)
        is_v05 = bool(cfg.MODEL.V05.ENABLED)
        is_v051 = bool(cfg.MODEL.V051.ENABLED)
        is_v052 = bool(cfg.MODEL.V052.ENABLED)
        is_v06 = bool(cfg.MODEL.V06.ENABLED)
        is_v061 = bool(cfg.MODEL.V061.ENABLED)
        is_v07 = bool(cfg.MODEL.V07.ENABLED)
        if sum((is_v03, is_v04, is_v05, is_v051, is_v052, is_v06, is_v061, is_v07)) > 1:
            raise ValueError("versioned SST-SAMTrack configurations are mutually exclusive")
        checkpoint_type = ("SSTSAMTrackV052" if is_v052 else
                           "SSTSAMTrackV07" if is_v07 else
                           "SSTSAMTrackV051" if is_v051 else
                           "SSTSAMTrackV061" if is_v061 else
                           "SSTSAMTrackV06" if is_v06 else
                           "SSTSAMTrackV05" if is_v05 else
                           "SSTSAMTrackV04" if is_v04 else
                           "SSTSAMTrackV03" if is_v03 else "SSTSAMTrack")
        resume_checkpoints = sorted(checkpoint_dir.glob(checkpoint_type + "_ep*.pth.tar"))
        resume_exists = bool(resume_checkpoints)
        if is_v07 or is_v061 or is_v06 or is_v052 or is_v051 or is_v05 or is_v04:
            from sst_samtrack_v04.model import SSTSAMTrackV04
            from sst_samtrack_v04.config import (model_config_from_cfg as v04_from_cfg,
                                                  model_config_from_checkpoint as v04_from_checkpoint)
            from sst_samtrack_v03.pretrained import load_aqatrack
            if is_v07 or is_v061 or is_v06:
                from sst_samtrack_v06.pretrained import load_aqatrack_hivit
            from sst_samtrack_v04.spectral_vit import load_vipt_blocks
            if is_v05:
                from sst_samtrack_v05.model import SSTSAMTrackV05
                from sst_samtrack_v05.config import (model_config_from_cfg as v05_from_cfg,
                                                      model_config_from_checkpoint as v05_from_checkpoint)
            if is_v051:
                from sst_samtrack_v051.model import SSTSAMTrackV051
                from sst_samtrack_v051.config import (model_config_from_cfg as v051_from_cfg,
                                                       model_config_from_checkpoint as v051_from_checkpoint)
            if is_v052:
                from sst_samtrack_v052.model import SSTSAMTrackV052
                from sst_samtrack_v052.config import (model_config_from_cfg as v052_from_cfg,
                                                       model_config_from_checkpoint as v052_from_checkpoint)
            if is_v06:
                from sst_samtrack_v06.model import SSTSAMTrackV06
                from sst_samtrack_v06.config import (model_config_from_cfg as v06_from_cfg,
                                                      model_config_from_checkpoint as v06_from_checkpoint)
            if is_v061:
                from sst_samtrack_v061.model import SSTSAMTrackV061
                from sst_samtrack_v061.config import (model_config_from_cfg as v061_from_cfg,
                                                       model_config_from_checkpoint as v061_from_checkpoint)
            if is_v07:
                from sst_samtrack_v07.model import SSTSAMTrackV07
                from sst_samtrack_v07.config import (model_config_from_cfg as v07_from_cfg,
                                                     model_config_from_checkpoint as v07_from_checkpoint)
            if resume_exists:
                saved = torch.load(resume_checkpoints[-1], map_location="cpu", weights_only=False)
                model_config = (v052_from_checkpoint(saved) if is_v052 else
                                v07_from_checkpoint(saved) if is_v07 else
                                v051_from_checkpoint(saved) if is_v051 else
                                v061_from_checkpoint(saved) if is_v061 else
                                v06_from_checkpoint(saved) if is_v06 else
                                v05_from_checkpoint(saved) if is_v05 else v04_from_checkpoint(saved))
            else:
                model_config = (v052_from_cfg(cfg) if is_v052 else
                                v07_from_cfg(cfg) if is_v07 else
                                v051_from_cfg(cfg) if is_v051 else
                                v061_from_cfg(cfg) if is_v061 else
                                v06_from_cfg(cfg) if is_v06 else
                                v05_from_cfg(cfg) if is_v05 else v04_from_cfg(cfg))
            net = (SSTSAMTrackV052(model_config, cfg, initialize_pretrained=not resume_exists)
                   if is_v052 else SSTSAMTrackV07(model_config, cfg, initialize_pretrained=not resume_exists)
                   if is_v07 else SSTSAMTrackV061(model_config, cfg, initialize_pretrained=not resume_exists)
                   if is_v061 else SSTSAMTrackV06(model_config, cfg, initialize_pretrained=not resume_exists)
                   if is_v06 else SSTSAMTrackV051(model_config, cfg, initialize_pretrained=not resume_exists)
                   if is_v051 else SSTSAMTrackV05(model_config, cfg, initialize_pretrained=not resume_exists)
                   if is_v05 else SSTSAMTrackV04(model_config, cfg, initialize_pretrained=not resume_exists))
            if resume_exists:
                print("SST-SAMTrack resume found; all base weights skipped")
            else:
                aq_path = os.environ.get("AQATRACK_CHECKPOINT") or cfg.MODEL.PRETRAIN.AQATRACK_PATH
                vi_path = os.environ.get("VIPT_CHECKPOINT") or cfg.MODEL.V04.VIPT_CHECKPOINT
                if not aq_path or not vi_path or (model_config.sam_enabled and not model_config.sam_checkpoint):
                    raise ValueError("fresh training requires AQATrack and ViPT, plus SAM2 when enabled")
                version = 'v052' if is_v052 else 'v07' if is_v07 else 'v061' if is_v061 else 'v06' if is_v06 else 'v051' if is_v051 else 'v05' if is_v05 else 'v04'
                aq_report = (load_aqatrack_hivit(net, aq_path,
                    Path(settings.save_dir) / (version + "_aqatrack_mapping.json")) if (is_v06 or is_v061 or is_v07) else
                    load_aqatrack(net, aq_path,
                    Path(settings.save_dir) / (version + "_aqatrack_mapping.json")))
                vi_report = load_vipt_blocks(net.spectral_vit, vi_path,
                    Path(settings.save_dir) / (version + "_vipt_mapping.json"))
                net.pretrain_report = {"aqatrack": aq_report, "vipt": vi_report}
                if net.sam_prior is not None:
                    net.pretrain_report["sam2"] = net.sam_prior.load_report
                print("v0.4 pretrained transfer:", aq_report["loaded_keys"],
                      "AQATrack keys and", vi_report["loaded_keys"], "ViPT keys")
        elif is_v03:
            from sst_samtrack_v03.model import SSTSAMTrackV03
            from sst_samtrack_v03.config import (model_config_from_cfg as v03_from_cfg,
                                                  model_config_from_checkpoint)
            from sst_samtrack_v03.pretrained import load_aqatrack
            if resume_exists:
                saved = torch.load(resume_checkpoints[-1], map_location="cpu", weights_only=False)
                if saved.get("net_type") != "SSTSAMTrackV03":
                    raise ValueError("v0.3 resume checkpoint type mismatch")
                model_config = model_config_from_checkpoint(saved)
            else:
                model_config = v03_from_cfg(cfg)
            net = SSTSAMTrackV03(model_config, cfg, initialize_pretrained=not resume_exists)
            if resume_exists:
                print("SST-SAMTrack v0.3 resume found; base weights skipped")
            else:
                aq_path = os.environ.get("AQATRACK_CHECKPOINT") or cfg.MODEL.PRETRAIN.AQATRACK_PATH
                if not aq_path:
                    raise ValueError("v0.3 fresh training requires an audited AQATrack checkpoint")
                net.pretrain_report = load_aqatrack(net, aq_path,
                    Path(settings.save_dir) / "v03_aqatrack_mapping.json")
                print("v0.3 AQATrack transfer:", net.pretrain_report["loaded_keys"], "keys")
        else:
            model_config = (model_config_from_resume(resume_checkpoints[-1], cfg)
                            if resume_exists else model_config_from_cfg(cfg))
            net = SSTSAMTrack(model_config, initialize_pretrained=not resume_exists)
            if resume_exists:
                print("SST-SAMTrack resume found; base pretrained transfer skipped")
            else:
                report = load_from_cfg(net, cfg.MODEL.PRETRAIN)
                print("Pretrained transfer:", {k: v.get("loaded_keys", v.get("matched", 0))
                                               for k, v in report["sources"].items()})
    else:
        raise ValueError("illegal script name")

    # wrap networks to distributed one
    net.cuda()
    if settings.local_rank != -1:
        # net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)  # add syncBN converter
        net = DDP(net, device_ids=[settings.local_rank], find_unused_parameters=True)
        settings.device = torch.device("cuda:%d" % settings.local_rank)
    else:
        settings.device = torch.device("cuda:0")
    settings.deep_sup = getattr(cfg.TRAIN, "DEEP_SUPERVISION", False)
    settings.distill = getattr(cfg.TRAIN, "DISTILL", False)
    settings.distill_loss_type = getattr(cfg.TRAIN, "DISTILL_LOSS_TYPE", "KL")
    # Loss functions and Actors
    if settings.script_name == "csstrack":
        focal_loss = FocalLoss()
        objective = {'giou': giou_loss, 'l1': l1_loss, 'focal': focal_loss, 'cls': BCEWithLogitsLoss()}
        loss_weight = {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1., 'cls': 1.0}
        actor = CSSTrackActor(net=net, objective=objective, loss_weight=loss_weight, settings=settings, cfg=cfg)
    elif settings.script_name == "sst_samtrack":
        objective = {'giou': giou_loss, 'l1': l1_loss, 'focal': FocalLoss()}
        loss_weight = {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1.0}
        actor = SSTSAMTrackActor(net=net, objective=objective, loss_weight=loss_weight,
                                 settings=settings, cfg=cfg)
    else:
        raise ValueError("illegal script name")

    # if cfg.TRAIN.DEEP_SUPERVISION:
    #     raise ValueError("Deep supervision is not supported now.")

    # Optimizer, parameters, and learning rates
    optimizer, lr_scheduler = get_optimizer_scheduler(net, cfg)
    use_amp = getattr(cfg.TRAIN, "AMP", False)
    loaders = [loader_train]
    if settings.script_name == 'sst_samtrack' and settings.has_independent_validation:
        loaders.append(loader_val)
    trainer = LTRTrainer(actor, loaders, optimizer, settings, lr_scheduler, use_amp=use_amp)

    # train process
    # SST runs must propagate an actual training error to the checked launcher.
    # The inherited fail_safe path catches the exception even when no retry remains.
    trainer.train(cfg.TRAIN.EPOCH, load_latest=True,
                  fail_safe=(settings.script_name != 'sst_samtrack'))
