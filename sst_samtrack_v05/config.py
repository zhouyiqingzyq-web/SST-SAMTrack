"""Versioned v0.5 construction, including strict checkpoint reconstruction."""
import os
from .model import V05Config


def model_config_from_cfg(cfg):
    from sst_samtrack_v04.config import model_config_from_cfg as v04_config
    base = vars(v04_config(cfg))
    item = cfg.MODEL.V05
    base.update(fusion_mode=item.FUSION_MODE, local_refine=item.LOCAL_REFINE,
                group_temporal=item.GROUP_TEMPORAL,
                template_condition=item.TEMPLATE_CONDITION, query_count=item.QUERY_COUNT,
                spectral_match=item.SPECTRAL_MATCH,
                direct_sam_fusion=item.DIRECT_SAM_FUSION,
                center_reg_mode=item.CENTER_REG_MODE)
    return V05Config(**base)


def model_config_from_checkpoint(saved):
    if saved.get('net_type') != 'SSTSAMTrackV05':
        raise ValueError('v0.5 checkpoint type mismatch')
    metadata = saved.get('sst_samtrack') or {}
    if 'model_config' not in metadata or 'net' not in saved:
        raise ValueError('v0.5 checkpoint lacks complete model state/configuration')
    config = dict(metadata['model_config'])
    config['prompt_blocks'] = tuple(config['prompt_blocks'])
    config['sam2_root'] = os.environ.get('SAM2_ROOT') or config['sam2_root']
    return V05Config(**config)
