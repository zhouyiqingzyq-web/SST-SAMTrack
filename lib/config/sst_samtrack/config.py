"""CSSTrack YAML schema with only SST-SAMTrack model and native-data additions."""
from copy import deepcopy

from lib.config.csstrack.config import cfg as baseline_cfg, _update_config

cfg = deepcopy(baseline_cfg)
cfg.DATA.NATIVE_SCALE = 1023.0
cfg.DATA.ANNOTATION_SCALE = 1.0
cfg.DATA.V04_MANIFEST = ""
cfg.DATA.V05_MANIFEST = ""
cfg.DATA.V051_MANIFEST = ""
cfg.DATA.V07_MANIFEST = ""
cfg.DATA.PROTOCOL = "legacy"
cfg.TRAIN.SAVE_EVERY_EPOCH = False
cfg.TRAIN.TRAIN_ONLY = False
cfg.TRAIN.IGNORE_INVISIBLE_TARGET = False
cfg.MODEL.SST = dict(
    VARIANT="tiny", C_MAX=25, SPECTRAL_DIM=128, FROZEN_BACKBONE=True,
    TARGET_CONDITION=True, NATIVE_SPECTRAL=True, BSSI=True,
    S_TO_V=True, V_TO_S=True, BSSI_STAGES=[3, 4], TEMPORAL=True,
    SPECTRAL_BIAS=True, HISTORY=4, TRAIN_MODE="joint_bidirectional",
    CONTEXT_DROP=0.1, TIME_BIAS=False,
)
cfg.MODEL.PRETRAIN = dict(
    SAM2_ENABLED=True, SAM2_PATH="", SAM2_TEMPORAL=False,
    AQATRACK_ENABLED=False, AQATRACK_PATH="", AQATRACK_SCOPE="center_tail",
    VIPT_ENABLED=False, VIPT_PATH="", VIPT_SCOPE="center_tail",
)
cfg.MODEL.V03 = dict(
    ENABLED=False, MODE="V1", C_MAX=25, FROZEN_HIVIT=True,
    GROUP_COUNT=1, SPECTRAL_DIM=128, PROMPT_BLOCKS=[5, 12],
    SAM2_ROOT="", SAM_VARIANT="tiny", SAM_CHECKPOINT="",
    CONTEXT_DROP=0.1, HISTORY=4, HIVIT_INPUT_NORM=False,
)
cfg.MODEL.V04 = dict(
    ENABLED=False, REVISION="legacy", C_MAX=25, GROUP_COUNT=2, SPECTRAL_DIM=128,
    WINDOW_ATTN_DEPTH=1, TARGET_AGGREGATION=True, DOMAIN_ADAPTER=True,
    VIT_DEPTH=4, FROZEN_VIT=True, FROZEN_HIVIT=True,
    PROMPT_BLOCKS=[5, 12], REVERSE_PROMPT=True,
    SAM2_ROOT="", SAM_VARIANT="tiny", SAM_CHECKPOINT="",
    VIPT_CHECKPOINT="", CONTEXT_DROP=.1, HISTORY=4,
    HIVIT_INPUT_NORM=True,
    SCFA_ENABLED=False, SCFA_TYPE="spectral_query",
    SCFA_INNER_DIM=64, SCFA_INIT_SCALE=.01,
    SAM_ENABLED=True,
)
cfg.MODEL.V05 = dict(
    ENABLED=False, FUSION_MODE="weighted", LOCAL_REFINE=False,
    GROUP_TEMPORAL=False, TEMPLATE_CONDITION=False, QUERY_COUNT=4,
    HISTORY=3, SPECTRAL_MATCH=False, DIRECT_SAM_FUSION=False,
    CENTER_REG_MODE="predicted", MATCH_LOSS_WEIGHT=0.0,
)
cfg.MODEL.V051 = dict(
    ENABLED=False, GROUP_MODE='legacy_soft', CG_WEIGHT=0.0,
    TEMPORAL_MODE='legacy_history',
    CROSS_GROUP_TEMPORAL=False, RELATIVE_SLOT_EMBED=False,
    MATCH_MODE='legacy_single', TEMPLATE_PART_QUERIES=4,
    MATCH_LOSS_WEIGHT=0.0, SAM_ADAPTER='legacy_scfa', BSSI_MODE='legacy',
    DECODER_MODE='legacy', USSTD_DIM=256, USSTD_HEADS=8,
)
cfg.MODEL.V052 = dict(
    ENABLED=False, EXPERIMENT_STAGE='r0a', CENTER_REG_MODE='predicted',
    DENSE_SIZE_OFFSET_WEIGHT=0.0, TEMPORAL_MODE='legacy_history',
    MATCH_MODE='legacy_single', MATCH_LOSS_WEIGHT=0.0,
    TEMPLATE_PART_QUERIES=4, CONTEXT_SIDE_FRACTION=1.0,
    CENTER_SCALE_MODE='legacy',
)
cfg.MODEL.V06 = dict(
    ENABLED=False, STAGE="p1_usstd", USSTD_DIM=256,
    USSTD_DEPTH=2, USSTD_HEADS=8, CENTER_REG_MODE="gt_center", CG_WEIGHT=1.0,
)
cfg.MODEL.V061 = dict(
    ENABLED=False, USSTD_DIM=256, USSTD_DEPTH=6, USSTD_HEADS=8,
    CENTER_REG_MODE="gt_center", CG_WEIGHT=1.0,
    DECODER_MODE="progressive6", AGGREGATE_STAGES=True,
    CSTP_MODE="original", CSTP_SPATIAL_DEPTH=1, CSTP_TEMPORAL_DEPTH=1,
)
cfg.MODEL.V07 = dict(
    ENABLED=False, USSTD_DIM=256, USSTD_DEPTH=6, USSTD_HEADS=8,
    CENTER_REG_MODE="gt_center", CG_WEIGHT=1.0,
    DECODER_MODE="progressive6", AGGREGATE_STAGES=True,
    CSTP_MODE="original", CSTP_SPATIAL_DEPTH=1, CSTP_TEMPORAL_DEPTH=1,
    BSSA_FFN_ZERO_INIT=False, BSSA_ADAPTER_DIM=0,
    CSTP_STABLE_INIT=False, SPATIAL_ALIGNED_FUSION=False,
    DIRECT_BASE_RESIDUAL=False,
    ORDERED_BAND_IDENTITY=False,
    SPECTRAL_MATCH=False,
    TARGET_CONDITIONED_NSRA=False,
    SAM_OUTPUT_ADAPTATION=False,
    CROSSFRAME_BAND_IDENTITY=False,
)


def update_config_from_file(filename, base_cfg=None):
    import yaml
    from easydict import EasyDict
    with open(filename) as file:
        experiment = EasyDict(yaml.safe_load(file))
    _update_config(cfg if base_cfg is None else base_cfg, experiment)


def model_config_from_cfg(config):
    import os
    from sst_samtrack.model import ModelConfig
    model = config.MODEL.SST
    root = os.environ.get("SAM2_ROOT")
    pretrain = config.MODEL.PRETRAIN
    checkpoint = (os.environ.get("SAM2_CHECKPOINT") or pretrain.SAM2_PATH) if pretrain.SAM2_ENABLED else None
    if not root:
        raise ValueError("SAM2_ROOT is required to construct the Hiera source module")
    if pretrain.SAM2_ENABLED and not checkpoint:
        raise ValueError("SAM2_CHECKPOINT or MODEL.PRETRAIN.SAM2_PATH is required")
    return ModelConfig(
        sam2_root=root, checkpoint=checkpoint, variant=model.VARIANT,
        c_max=model.C_MAX, spectral_dim=model.SPECTRAL_DIM,
        frozen_backbone=model.FROZEN_BACKBONE,
        target_condition=model.TARGET_CONDITION, native_spectral=model.NATIVE_SPECTRAL,
        bssi=model.BSSI, s_to_v=model.S_TO_V, v_to_s=model.V_TO_S,
        bssi_stages=tuple(model.BSSI_STAGES), temporal=model.TEMPORAL,
        spectral_bias=model.SPECTRAL_BIAS, history=model.HISTORY,
        train_mode=model.TRAIN_MODE, context_drop=model.CONTEXT_DROP,
        time_bias=model.TIME_BIAS,
    )


