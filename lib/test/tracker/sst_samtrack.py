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
        required_type = "SSTSAMTrackV03" if is_v03 else "SSTSAMTrack"
        if checkpoint.get("net_type") != required_type:
            raise ValueError("checkpoint architecture differs from selected SST-SAMTrack configuration")
        metadata = checkpoint.get("sst_samtrack") or {}
        if "model_config" not in metadata:
            raise ValueError("checkpoint lacks full SST-SAMTrack model configuration")
        if is_v03:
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
        if is_v03 and hasattr(model, "sam_prior"):
            model.sam_prior.load_report = metadata.get("sam2_load_report")
        elif not is_v03:
            model.backbone.load_report = metadata.get("sam2_load_report")
        self.online = OnlineTracker(model, device=device,
                                    template_size=params.template_size,
                                    search_size=params.search_size,
                                    factor=params.search_factor,
                                    template_factor=params.template_factor)
        self.save_all_boxes = params.save_all_boxes

    def initialize(self, image, info: dict):
        result = self.online.initialize(image, info["init_bbox"])
        if self.save_all_boxes:
            result["all_boxes"] = result["target_bbox"]
            result["all_scores"] = [1.0]
        return result

    def track(self, image, info: dict = None):
        result = self.online.track(image)
        if self.save_all_boxes:
            result["all_boxes"] = result["target_bbox"]
            result["all_scores"] = [result["score"]]
        return result


def get_tracker_class():
    return SSTSAMTrackTracker
