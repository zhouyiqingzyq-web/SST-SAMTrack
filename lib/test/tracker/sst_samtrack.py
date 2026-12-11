"""CSSTrack BaseTracker entry for native HSI SST-SAMTrack inference."""
import torch

from lib.test.tracker.basetracker import BaseTracker
from lib.config.sst_samtrack.config import model_config_from_cfg
from sst_samtrack.model import SSTSAMTrack
from sst_samtrack.online import OnlineTracker


class SSTSAMTrackTracker(BaseTracker):
    def __init__(self, params, dataset_name):
        super().__init__(params)
        if not params.checkpoint:
            raise ValueError("SST-SAMTrack requires --checkpoint_path")
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = SSTSAMTrack(model_config_from_cfg(params.cfg))
        import hashlib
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
        if checkpoint.get("net_type") != "SSTSAMTrack":
            raise ValueError("checkpoint is not a full SST-SAMTrack trainer checkpoint")
        import dataclasses
        metadata = checkpoint.get("sst_samtrack") or {}
        if metadata.get("model_config") != dataclasses.asdict(model.config):
            raise ValueError("tracker model configuration differs from checkpoint")
        if metadata.get("sam2_load_report") != model.backbone.load_report:
            raise ValueError("tracker SAM2 initialization differs from checkpoint")
        model.load_state_dict(checkpoint["net"], strict=True)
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
