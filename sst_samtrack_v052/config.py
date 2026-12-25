"""Strict independent v0.5.2 configuration and checkpoint reconstruction."""
import os
from copy import deepcopy
from dataclasses import asdict, fields

from sst_samtrack_v051.config import model_config_from_cfg as v051_from_cfg
from .model import V052Config


def model_config_from_cfg(cfg):
    if not cfg.MODEL.V052.ENABLED or any(cfg.MODEL[name].ENABLED for name in
                                    ('V03', 'V04', 'V05', 'V051', 'V06', 'V061', 'V07')):
        raise ValueError('v0.5.2 requires an exclusive version switch')
    if cfg.DATA.PROTOCOL != 'official_full_train' or not cfg.TRAIN.TRAIN_ONLY:
        raise ValueError('v0.5.2 requires official full training with no val loader')
    inherited = deepcopy(cfg)
    inherited.MODEL.V051.ENABLED = True
    inherited.MODEL.V05.CENTER_REG_MODE = cfg.MODEL.V052.CENTER_REG_MODE
    inherited.MODEL.V051.TEMPORAL_MODE = cfg.MODEL.V052.TEMPORAL_MODE
    inherited.MODEL.V051.MATCH_MODE = cfg.MODEL.V052.MATCH_MODE
    inherited.MODEL.V051.MATCH_LOSS_WEIGHT = cfg.MODEL.V052.MATCH_LOSS_WEIGHT
    inherited.MODEL.V051.TEMPLATE_PART_QUERIES = cfg.MODEL.V052.TEMPLATE_PART_QUERIES
    base = vars(v051_from_cfg(inherited))
    base.update(experiment_stage=cfg.MODEL.V052.EXPERIMENT_STAGE,
                dense_size_offset_weight=cfg.MODEL.V052.DENSE_SIZE_OFFSET_WEIGHT,
                context_side_fraction=cfg.MODEL.V052.CONTEXT_SIDE_FRACTION,
                center_scale_mode=cfg.MODEL.V052.CENTER_SCALE_MODE)
    return V052Config(**base)


def model_config_from_checkpoint(saved):
    if saved.get('net_type') != 'SSTSAMTrackV052':
        raise ValueError('v0.5.2 checkpoint type mismatch')
    metadata = saved.get('sst_samtrack') or {}
    if 'model_config' not in metadata or 'net' not in saved:
        raise ValueError('v0.5.2 checkpoint lacks complete state/configuration')
    config = dict(metadata['model_config'])
    expected = {field.name for field in fields(V052Config)}
    # R0a formal training started before R2b introduced this inactive field.
    # Reconstruct only that known legacy shape; R2b checkpoints must carry
    # their actual context geometry explicitly.
    if ('context_side_fraction' not in config and
            config.get('experiment_stage') != 'r2b'):
        config['context_side_fraction'] = 1.0
    config.setdefault('sam_enabled', True)
    config.setdefault('center_scale_mode', 'legacy')
    if set(config) != expected:
        raise ValueError(f'v0.5.2 checkpoint config keys differ: {sorted(set(config) ^ expected)}')
    config['prompt_blocks'] = tuple(config['prompt_blocks'])
    if config['sam_enabled']:
        config['sam2_root'] = os.environ.get('SAM2_ROOT') or config['sam2_root']
    return V052Config(**config)


def verify_evaluation_config(saved_config, cfg):
    expected = asdict(model_config_from_cfg(cfg))
    actual = asdict(saved_config)
    expected.pop('sam2_root')
    actual.pop('sam2_root')
    if actual != expected:
        changed = {key: (actual[key], expected[key]) for key in expected
                   if actual[key] != expected[key]}
        raise ValueError(f'v0.5.2 evaluation config differs from checkpoint: {changed}')
