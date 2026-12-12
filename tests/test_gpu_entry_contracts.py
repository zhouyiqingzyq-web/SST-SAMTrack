"""Cheap entry and split checks executed with the same Python as GPU runs."""
import importlib.util
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lib.config.sst_samtrack.config import cfg
from lib.train.base_functions import build_dataloaders, get_optimizer_scheduler, update_settings
from tracking.test_epoch import run_tracker


def test_launcher_uses_current_python_and_propagates_failure(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "tracking" / "train.py"
    spec = importlib.util.spec_from_file_location("sst_train_launcher", path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    called = {}

    def check_command(command, check):
        called["command"] = command
        called["check"] = check

    monkeypatch.setattr(launcher.subprocess, "run", check_command)
    monkeypatch.setattr(launcher, "parse_args", lambda: SimpleNamespace(
        script="sst_samtrack", config="base_plus_gpu_smoke", save_dir="output/probe",
        mode="single", nproc_per_node=1, use_lmdb=0, script_prv=None,
        config_prv=None, use_wandb=0, distill=0, script_teacher=None,
        config_teacher=None, rank=None, world_size=None, ip="127.0.0.1", port=20000))
    launcher.main()
    assert called["command"][0] == launcher.sys.executable
    assert called["command"][1] == "lib/train/run_training.py"
    assert called["check"] is True


def test_explicit_cuda_evaluation_never_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA evaluation requested"):
        run_tracker("sst_samtrack", "base_plus", "probe", dataset_name="sst_hot2020",
                    checkpoint_path="unused", device="cuda")


def _empty_split(root, name):
    hsi = root / name / "HSI"
    hsi.mkdir(parents=True)
    for frame in range(24):
        (hsi / f"{frame + 1:04d}.png").touch()
    (hsi / "groundtruth_rect.txt").write_text(("1\t1\t4\t4\n") * 24)


def test_native_train_and_val_are_distinct_and_test_is_rejected(tmp_path, monkeypatch):
    train_root, val_root = tmp_path / "train", tmp_path / "val"
    _empty_split(train_root, "train_sequence")
    _empty_split(val_root, "val_sequence")
    monkeypatch.setenv("SST_HOT2020_TRAIN", str(train_root))
    monkeypatch.setenv("SST_HOT2020_VAL", str(val_root))
    config = deepcopy(cfg)
    config.DATA.TRAIN.DATASETS_NAME = ["HOT2020"]
    config.DATA.VAL.DATASETS_NAME = ["HOT2020"]
    config.DATA.TRAIN.SAMPLE_PER_EPOCH = 1
    config.DATA.VAL.SAMPLE_PER_EPOCH = 1
    config.TRAIN.BATCH_SIZE = 1
    config.TRAIN.NUM_WORKER = 0
    settings = SimpleNamespace(script_name="sst_samtrack", local_rank=-1)
    update_settings(settings, config)
    train, val = build_dataloaders(config, settings)
    assert Path(train.dataset.datasets.HOTDataRootDir) == train_root
    assert Path(val.dataset.datasets.HOTDataRootDir) == val_root
    assert settings.has_independent_validation
    monkeypatch.setenv("SST_HOT2020_TEST", str(val_root))
    with pytest.raises(ValueError, match="final test split"):
        build_dataloaders(config, settings)


def test_ddp_prefix_keeps_hiera_learning_rate_group():
    class SmallModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Module()
            self.backbone.trunk = torch.nn.Linear(2, 2)
            self.backbone.neck = torch.nn.Linear(2, 2)
            self.spectral = torch.nn.Linear(2, 2)
            self.head = torch.nn.Linear(2, 2)

    wrapped = torch.nn.Module()
    wrapped.module = SmallModel()
    config = deepcopy(cfg)
    config.MODEL.BACKBONE.TYPE = "sam2.1_hiera_base_plus"
    optimizer, _ = get_optimizer_scheduler(wrapped, config)
    assert len(optimizer.param_groups[0]["params"]) == 4
    assert len(optimizer.param_groups[1]["params"]) == 4
    assert optimizer.param_groups[1]["lr"] == pytest.approx(
        config.TRAIN.LR * config.TRAIN.BACKBONE_MULTIPLIER)
