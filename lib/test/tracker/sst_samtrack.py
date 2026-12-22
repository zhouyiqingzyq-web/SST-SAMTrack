"""CSSTrack BaseTracker entry for native HSI SST-SAMTrack inference."""
import torch

from lib.test.tracker.basetracker import BaseTracker
from sst_samtrack.model import ModelConfig, SSTSAMTrack
from sst_samtrack.online import OnlineTracker


class SSTSAMTrackTracker(BaseTracker):
    def __init__(self, params, dataset_name):
        super().__init__(params)
        if not params.checkpoint:
            raise ValueError("SST-SAMTrack requires --checkpoint_path")
        requested_device = getattr(params, "device", "auto")
        if requested_device == "auto":
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(requested_device)
            if device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA evaluation requested but no usable GPU is visible")
        import hashlib
        import os
        from pathlib import Path
        checkpoint_path = Path(params.checkpoint)
        sidecar = Path(str(checkpoint_path) + ".sha256")
        if not sidecar.is_file():
            raise FileNotFoundError(sidecar)
        hasher = hashlib.sha256()
        with checkpoint_path.open("rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(8 * 1024 * 1024), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
        if digest != sidecar.read_text().strip():
            raise ValueError("SST-SAMTrack checkpoint hash mismatch")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        is_v03 = bool(params.cfg.MODEL.V03.ENABLED)
        is_v04 = bool(params.cfg.MODEL.V04.ENABLED)
        is_v05 = bool(params.cfg.MODEL.V05.ENABLED)
        is_v051 = bool(params.cfg.MODEL.V051.ENABLED)
        is_v052 = bool(params.cfg.MODEL.V052.ENABLED)
        is_v06 = bool(params.cfg.MODEL.V06.ENABLED)
        is_v061 = bool(params.cfg.MODEL.V061.ENABLED)
        is_v07 = bool(params.cfg.MODEL.V07.ENABLED)
        if sum((is_v03, is_v04, is_v05, is_v051, is_v052, is_v06, is_v061, is_v07)) > 1:
            raise ValueError("versioned SST-SAMTrack test configurations are mutually exclusive")
        required_type = ("SSTSAMTrackV052" if is_v052 else
                         "SSTSAMTrackV07" if is_v07 else
                         "SSTSAMTrackV051" if is_v051 else
                         "SSTSAMTrackV061" if is_v061 else
                         "SSTSAMTrackV06" if is_v06 else
                         "SSTSAMTrackV05" if is_v05 else
                         "SSTSAMTrackV04" if is_v04 else
                         "SSTSAMTrackV03" if is_v03 else "SSTSAMTrack")
        if checkpoint.get("net_type") != required_type:
            raise ValueError("checkpoint architecture differs from selected SST-SAMTrack configuration")
        metadata = checkpoint.get("sst_samtrack") or {}
        if "model_config" not in metadata:
            raise ValueError("checkpoint lacks full SST-SAMTrack model configuration")
        if is_v052:
            from sst_samtrack_v052.model import SSTSAMTrackV052
            from sst_samtrack_v052.config import model_config_from_checkpoint, verify_evaluation_config
            model_config = model_config_from_checkpoint(checkpoint)
            verify_evaluation_config(model_config, params.cfg)
            model = SSTSAMTrackV052(model_config, params.cfg, initialize_pretrained=False)
        elif is_v07:
            from sst_samtrack_v07.model import SSTSAMTrackV07
            from sst_samtrack_v07.config import model_config_from_checkpoint
            model_config = model_config_from_checkpoint(checkpoint)
            expected = params.cfg.MODEL.V07
            if (model_config.decoder_mode != expected.DECODER_MODE or
                    model_config.usstd_depth != expected.USSTD_DEPTH or
                    model_config.usstd_dim != expected.USSTD_DIM or
                    model_config.usstd_heads != expected.USSTD_HEADS or
                    model_config.center_reg_mode != expected.CENTER_REG_MODE or
                    model_config.aggregate_stages != expected.AGGREGATE_STAGES or
                    model_config.cstp_mode != expected.CSTP_MODE or
                    model_config.cstp_spatial_depth != expected.CSTP_SPATIAL_DEPTH or
                    model_config.cstp_temporal_depth != expected.CSTP_TEMPORAL_DEPTH or
                    model_config.bssa_ffn_zero_init != expected.BSSA_FFN_ZERO_INIT or
                    model_config.bssa_adapter_dim != expected.BSSA_ADAPTER_DIM or
                    model_config.cstp_stable_init != expected.CSTP_STABLE_INIT or
                    model_config.spatial_aligned_fusion != expected.SPATIAL_ALIGNED_FUSION or
                    model_config.direct_base_residual != expected.DIRECT_BASE_RESIDUAL or
                    model_config.ordered_band_identity != expected.ORDERED_BAND_IDENTITY or
                    model_config.spectral_match != expected.SPECTRAL_MATCH or
                    model_config.target_conditioned_nsra != expected.TARGET_CONDITIONED_NSRA or
                    model_config.sam_output_adaptation != expected.SAM_OUTPUT_ADAPTATION or
                    model_config.crossframe_band_identity != expected.CROSSFRAME_BAND_IDENTITY or
                    model_config.cg_weight != expected.CG_WEIGHT):
                raise ValueError('v0.7 evaluation architecture differs from checkpoint')
            model = SSTSAMTrackV07(model_config, params.cfg, initialize_pretrained=False)
        elif is_v061:
            from sst_samtrack_v061.model import SSTSAMTrackV061
            from sst_samtrack_v061.config import model_config_from_checkpoint
            model_config = model_config_from_checkpoint(checkpoint)
            expected = params.cfg.MODEL.V061
            if (model_config.decoder_mode != expected.DECODER_MODE or
                    model_config.usstd_depth != expected.USSTD_DEPTH or
                    model_config.usstd_dim != expected.USSTD_DIM or
                    model_config.usstd_heads != expected.USSTD_HEADS or
                    model_config.center_reg_mode != expected.CENTER_REG_MODE or
                    model_config.aggregate_stages != expected.AGGREGATE_STAGES or
                    model_config.cstp_mode != expected.CSTP_MODE or
                    model_config.cstp_spatial_depth != getattr(expected, 'CSTP_SPATIAL_DEPTH', 1) or
                    model_config.cstp_temporal_depth != getattr(expected, 'CSTP_TEMPORAL_DEPTH', 1) or
                    model_config.cg_weight != expected.CG_WEIGHT):
                raise ValueError('v0.6.1 evaluation architecture differs from checkpoint')
            model = SSTSAMTrackV061(model_config, params.cfg, initialize_pretrained=False)
        elif is_v06:
            from sst_samtrack_v06.model import SSTSAMTrackV06
            from sst_samtrack_v06.config import model_config_from_checkpoint
            model_config = model_config_from_checkpoint(checkpoint)
            expected = params.cfg.MODEL.V06
            if (model_config.stage != expected.STAGE or
                    model_config.usstd_dim != expected.USSTD_DIM or
                    model_config.center_reg_mode != expected.CENTER_REG_MODE or
                    model_config.cg_weight != expected.CG_WEIGHT or
                    model_config.group_count != params.cfg.MODEL.V04.GROUP_COUNT):
                raise ValueError('v0.6 evaluation architecture differs from checkpoint')
            model = SSTSAMTrackV06(model_config, params.cfg, initialize_pretrained=False)
        elif is_v051:
            from sst_samtrack_v051.model import SSTSAMTrackV051
            from sst_samtrack_v051.config import model_config_from_checkpoint, verify_evaluation_config
            model_config = model_config_from_checkpoint(checkpoint)
            verify_evaluation_config(model_config, params.cfg)
            model = SSTSAMTrackV051(model_config, params.cfg, initialize_pretrained=False)
        elif is_v05:
            from sst_samtrack_v05.model import SSTSAMTrackV05
            from sst_samtrack_v05.config import model_config_from_checkpoint
            model_config = model_config_from_checkpoint(checkpoint)
            expected = params.cfg.MODEL.V05
            if (model_config.fusion_mode != expected.FUSION_MODE or
                    model_config.group_temporal != expected.GROUP_TEMPORAL or
                    model_config.spectral_match != expected.SPECTRAL_MATCH or
                    model_config.direct_sam_fusion != expected.DIRECT_SAM_FUSION or
                    model_config.center_reg_mode != expected.CENTER_REG_MODE):
                raise ValueError('v0.5 evaluation architecture differs from checkpoint')
            model = SSTSAMTrackV05(model_config, params.cfg, initialize_pretrained=False)
        elif is_v04:
            from sst_samtrack_v04.model import SSTSAMTrackV04
            from sst_samtrack_v04.config import model_config_from_checkpoint
            model_config = model_config_from_checkpoint(checkpoint)
            if (model_config.group_count != params.cfg.MODEL.V04.GROUP_COUNT or
                    model_config.vit_depth != params.cfg.MODEL.V04.VIT_DEPTH or
                    model_config.revision != params.cfg.MODEL.V04.REVISION or
                    model_config.scfa_enabled != params.cfg.MODEL.V04.SCFA_ENABLED or
                    (model_config.scfa_enabled and (
                        model_config.scfa_type != params.cfg.MODEL.V04.SCFA_TYPE or
                        model_config.scfa_inner_dim != params.cfg.MODEL.V04.SCFA_INNER_DIM))):
                raise ValueError("v0.4 evaluation architecture differs from checkpoint")
            model_config.sam2_root = os.environ.get("SAM2_ROOT", model_config.sam2_root)
            model = SSTSAMTrackV04(model_config, params.cfg, initialize_pretrained=False)
        elif is_v03:
            from sst_samtrack_v03.model import SSTSAMTrackV03
            from sst_samtrack_v03.config import model_config_from_checkpoint
            model_config = model_config_from_checkpoint(checkpoint)
            if model_config.mode != params.cfg.MODEL.V03.MODE:
                raise ValueError("v0.3 mode differs from checkpoint")
            model_config.sam2_root = os.environ.get("SAM2_ROOT", model_config.sam2_root)
            model = SSTSAMTrackV03(model_config, params.cfg, initialize_pretrained=False)
        else:
            model_config = ModelConfig(**metadata["model_config"])
            if model_config.variant != params.cfg.MODEL.SST.VARIANT:
                raise ValueError("tracker model variant differs from checkpoint")
            model_config.sam2_root = os.environ.get("SAM2_ROOT", model_config.sam2_root)
            model = SSTSAMTrack(model_config, initialize_pretrained=False)
        model.load_state_dict(checkpoint["net"], strict=True)
        if (is_v03 or is_v04 or is_v05 or is_v051 or is_v052 or is_v06 or is_v061 or is_v07) and getattr(model, "sam_prior", None) is not None:
            model.sam_prior.load_report = metadata.get("sam2_load_report")
        elif not is_v03 and hasattr(model, 'backbone'):
            model.backbone.load_report = metadata.get("sam2_load_report")
        self.online = OnlineTracker(model, device=device,
                                    template_size=params.template_size,
                                    search_size=params.search_size,
                                    factor=params.search_factor,
                                    template_factor=params.template_factor)
        self.domain_id = (getattr(params, "spectral_domain", None) if (is_v04 or is_v05 or is_v051 or is_v052 or is_v06 or is_v061 or is_v07) else 0)
        if (is_v04 or is_v05 or is_v051 or is_v052 or is_v06 or is_v061 or is_v07) and self.domain_id is None:
            raise ValueError("v0.4 evaluation requires an explicitly registered spectral domain")
        self.save_all_boxes = params.save_all_boxes

    def initialize(self, image, info: dict):
        result = self.online.initialize(image, info["init_bbox"], domain=self.domain_id)
        if self.save_all_boxes:
            result["all_boxes"] = result["target_bbox"]
            result["all_scores"] = [1.0]
        return result

    def track(self, image, info: dict = None):
        result = self.online.track(image, domain=self.domain_id)
        if self.save_all_boxes:
            result["all_boxes"] = result["target_bbox"]
            result["all_scores"] = [result["score"]]
        return result


def get_tracker_class():
    return SSTSAMTrackTracker
