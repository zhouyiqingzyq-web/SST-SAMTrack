"""Local paths for the inherited CSSTrack training framework."""
import os
from pathlib import Path


class EnvironmentSettings:
    def __init__(self):
        workspace = Path(__file__).resolve().parents[3]
        self.workspace_dir = str(workspace)
        self.tensorboard_dir = str(workspace / "tensorboard")
        self.pretrained_networks = str(workspace / "pretrained_models")
        self.hot2020_dir = os.environ.get("SST_HOT2020_TRAIN", "")
        self.lasot_dir = ""
        self.got10k_dir = ""
        self.got10k_val_dir = ""
        self.trackingnet_dir = ""
        self.coco_dir = ""
        self.imagenet_dir = ""
