"""Strict v0.5.1 config construction and checkpoint reconstruction."""
import os
from dataclasses import asdict, fields

from sst_samtrack_v05.config import model_config_from_cfg as v05_from_cfg
from .model import V051Config


def model_config_from_cfg(cfg):
    if cfg.MODEL.V05.ENABLED or not cfg.MODEL.V051.ENABLED:
        raise ValueError('v0.5.1 requires its exclusive version switch')
    base = vars(v05_from_cfg(cfg))
    item = cfg.MODEL.V051
    base.update(temporal_mode=item.TEMPORAL_MODE,
                group_mode=item.GROUP_MODE,
                cg_weight=item.CG_WEIGHT,
                cross_group_temporal=item.CROSS_GROUP_TEMPORAL,
                relative_slot_embed=item.RELATIVE_SLOT_EMBED,
                match_mode=item.MATCH_MODE,
                template_part_queries=item.TEMPLATE_PART_QUERIES,
                match_loss_weight=item.MATCH_LOSS_WEIGHT,
                sam_adapter=item.SAM_ADAPTER,
                bssi_mode=item.BSSI_MODE,
                decoder_mode=item.DECODER_MODE,
                usstd_dim=item.USSTD_DIM,
                usstd_heads=item.USSTD_HEADS)
    return V051Config(**base)


def model_config_from_checkpoint(saved):
    if saved.get('net_type') != 'SSTSAMTrackV051':
        raise ValueError('v0.5.1 checkpoint type mismatch')
    metadata = saved.get('sst_samtrack') or {}
    if 'model_config' not in metadata or 'net' not in saved:
        raise ValueError('v0.5.1 checkpoint lacks complete state/configuration')
    config = dict(metadata['model_config'])
    required = {field.name for field in fields(V051Config)}
    missing = required - config.keys()
    extra = config.keys() - required
    if missing or extra:
        raise ValueError(f'v0.5.1 checkpoint model config keys differ: missing={sorted(missing)}, extra={sorted(extra)}')
    config['prompt_blocks'] = tuple(config['prompt_blocks'])
    config['sam2_root'] = os.environ.get('SAM2_ROOT') or config['sam2_root']
    return V051Config(**config)


def verify_evaluation_config(checkpoint_config, cfg):
    """Reject silent inference changes to inherited as well as v0.5.1 switches."""
    expected = asdict(model_config_from_cfg(cfg))
    actual = asdict(checkpoint_config)
    # The SAM2 source tree can be relocated without changing the model.
    expected.pop('sam2_root')
    actual.pop('sam2_root')
    mismatched = {key: (actual[key], expected[key]) for key in expected
                  if actual[key] != expected[key]}
    if mismatched:
        raise ValueError(f'v0.5.1 evaluation config differs from checkpoint: {mismatched}')
