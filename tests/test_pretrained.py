"""Center Head transfer must preserve the new input layer and source precedence."""
import torch
from torch import nn
from types import SimpleNamespace
import hashlib

from lib.models.layers.head import CenterPredictor
from sst_samtrack.head import CenterHead
from sst_samtrack.model import ModelConfig
from sst_samtrack.pretrained import transfer_center_tail, model_config_from_resume


class HeadOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = CenterHead()


def test_tracking_checkpoints_transfer_only_compatible_tail(tmp_path):
    source = CenterPredictor(inplanes=512, channel=256, feat_sz=16)
    with torch.no_grad():
        source.conv2_ctr[0].weight.fill_(0.125)
    path = tmp_path / "tracking.pth.tar"
    torch.save({"net": {"box_head." + k: v for k, v in source.state_dict().items()}}, path)
    target = HeadOnly()
    first_conv = target.head.predictor.conv1_ctr[0].weight.detach().clone()
    claimed = set()
    first = transfer_center_tail(target, "aqatrack", path, claimed)
    assert first["loaded_keys"] == 69
    assert torch.equal(target.head.predictor.conv1_ctr[0].weight, first_conv)
    assert torch.all(target.head.predictor.conv2_ctr[0].weight == 0.125)
    second = transfer_center_tail(target, "vipt", path, claimed)
    assert second["loaded_keys"] == 0
    assert second["status"] == "NO_EFFECTIVE_TRANSFER"
    assert torch.all(target.head.predictor.conv2_ctr[0].weight == 0.125)


def test_resume_config_needs_only_full_checkpoint(tmp_path, monkeypatch):
    monkeypatch.delenv("SAM2_CHECKPOINT", raising=False)
    saved = ModelConfig(sam2_root="/offline/sam2", checkpoint="/offline/tiny.pt", variant="tiny")
    path = tmp_path / "SSTSAMTrack_ep0001.pth.tar"
    torch.save({"net_type": "SSTSAMTrack", "sst_samtrack": {
        "model_config": vars(saved)}}, path)
    sidecar = tmp_path / (path.name + ".sha256")
    sidecar.write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "\n")
    config = SimpleNamespace(MODEL=SimpleNamespace(SST=SimpleNamespace(VARIANT="tiny")))
    assert model_config_from_resume(path, config) == saved
    config.MODEL.SST.VARIANT = "base_plus"
    try:
        model_config_from_resume(path, config)
    except ValueError as exc:
        assert "variant differs" in str(exc)
    else:
        raise AssertionError("mismatched architecture was accepted")
    sidecar.write_text("0" * 64)
    try:
        model_config_from_resume(path, config)
    except ValueError as exc:
        assert "hash mismatch" in str(exc)
    else:
        raise AssertionError("tampered checkpoint was accepted")
