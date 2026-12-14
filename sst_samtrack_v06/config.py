"""Strict construction and checkpoint metadata for the independent P1 pilot."""
import os

from .model import V06Config


def model_config_from_cfg(cfg):
    from sst_samtrack_v04.config import model_config_from_cfg as v04_config
    base = vars(v04_config(cfg))
    item = cfg.MODEL.V06
    base.update(usstd_dim=item.USSTD_DIM, usstd_depth=item.USSTD_DEPTH,
                usstd_heads=item.USSTD_HEADS, stage=item.STAGE,
                center_reg_mode=item.CENTER_REG_MODE, cg_weight=item.CG_WEIGHT)
    return V06Config(**base)


def model_config_from_checkpoint(saved):
    if saved.get('net_type') != 'SSTSAMTrackV06':
        raise ValueError('v0.6 checkpoint type mismatch')
    metadata = saved.get('sst_samtrack') or {}
    if 'net' not in saved or 'model_config' not in metadata:
        raise ValueError('v0.6 checkpoint lacks complete state/config')
    fields = dict(metadata['model_config'])
    fields['prompt_blocks'] = tuple(fields['prompt_blocks'])
    fields['sam2_root'] = os.environ.get('SAM2_ROOT') or fields['sam2_root']
    return V06Config(**fields)
