"""Strict independent configuration and checkpoint identity for v0.6.1."""
import os

from .model import V061Config


def model_config_from_cfg(cfg):
    from sst_samtrack_v04.config import model_config_from_cfg as v04_config
    base = vars(v04_config(cfg))
    item = cfg.MODEL.V061
    base.update(usstd_dim=item.USSTD_DIM, usstd_depth=item.USSTD_DEPTH,
                usstd_heads=item.USSTD_HEADS, stage='full',
                center_reg_mode=item.CENTER_REG_MODE, cg_weight=item.CG_WEIGHT,
                decoder_mode=item.DECODER_MODE,
                aggregate_stages=item.AGGREGATE_STAGES, cstp_mode=item.CSTP_MODE,
                cstp_spatial_depth=getattr(item, 'CSTP_SPATIAL_DEPTH', 1),
                cstp_temporal_depth=getattr(item, 'CSTP_TEMPORAL_DEPTH', 1))
    return V061Config(**base)


def model_config_from_checkpoint(saved):
    if saved.get('net_type') != 'SSTSAMTrackV061':
        raise ValueError('v0.6.1 checkpoint type mismatch')
    metadata = saved.get('sst_samtrack') or {}
    if 'net' not in saved or 'model_config' not in metadata:
        raise ValueError('v0.6.1 checkpoint lacks complete state/config')
    fields = dict(metadata['model_config'])
    fields['prompt_blocks'] = tuple(fields['prompt_blocks'])
    fields['sam2_root'] = os.environ.get('SAM2_ROOT') or fields['sam2_root']
    return V061Config(**fields)
