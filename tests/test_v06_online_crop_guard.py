"""A boundary prediction must remain a valid crop on the next online frame."""

import unittest
from types import SimpleNamespace

import torch

from sst_samtrack.online import OnlineTracker


class SSTSAMTrackV06:
    config = SimpleNamespace(c_max=25)

    def __init__(self):
        self.head = self

    def to(self, _device):
        return self

    def eval(self):
        return self

    def decode(self, _output, use_hann=False):
        assert not use_hann
        return torch.tensor([[0.0, 0.0, 0.01, 0.01]])

    def forward_step(self, *args):
        return {"score_map": torch.ones(1, 1, 16, 16)}, torch.empty(1)

    def append_history(self, history, *args, **kwargs):
        return history


class TestV06OnlineCropGuard(unittest.TestCase):
    def test_boundary_prediction_remains_croppable(self):
        tracker = OnlineTracker(SSTSAMTrackV06(), device="cpu")
        tracker.previous = torch.tensor([0.0, 0.0, 1.0, 1.0])
        tracker.template_state = object()
        tracker.history = object()
        image = torch.zeros(15, 128, 128)
        first = tracker.track(image)
        self.assertGreaterEqual(first["target_bbox"][2], 1)
        self.assertGreaterEqual(first["target_bbox"][3], 1)
        second = tracker.track(image)
        self.assertGreaterEqual(second["target_bbox"][2], 1)
        self.assertGreaterEqual(second["target_bbox"][3], 1)


if __name__ == "__main__":
    unittest.main()
