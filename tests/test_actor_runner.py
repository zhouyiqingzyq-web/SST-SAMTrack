"""Slot pairing and causal runner interface regressions."""
from types import SimpleNamespace
from unittest import SkipTest
import numpy as np

import torch
try:
    import torchvision  # inherited CSSTrack utility import requirement
except ImportError as exc:
    raise SkipTest("actor/runner checks require the CSSTrack environment with torchvision") from exc

from lib.train.actors.sst_samtrack import SSTSAMTrackActor
from lib.test.tracker.sst_samtrack import SSTSAMTrackTracker
from lib.utils.box_ops import giou_loss


def test_actor_keeps_four_search_slots_and_two_samples_aligned():
    slots, batch = 4, 2
    search_gt = torch.tensor([
        [[.10, .10, .20, .20], [.12, .15, .18, .22]],
        [[.20, .10, .20, .20], [.22, .15, .18, .22]],
        [[.30, .10, .20, .20], [.32, .15, .18, .22]],
        [[.40, .10, .20, .20], [.42, .15, .18, .22]],
    ])

    class ProbeNet:
        config = SimpleNamespace(c_max=25)

        def __call__(self, template, searches, box, mask, domain, frame_ids=None):
            assert template.shape == (batch, 25, 128, 128)
            assert searches.shape == (batch, slots, 25, 256, 256)
            assert torch.equal(mask[:, :16], torch.ones(batch, 16, dtype=torch.bool))
            assert not mask[:, 16:].any()
            assert torch.equal(frame_ids, data["search_frame_ids"].T)
            outputs = []
            for slot in range(slots):
                gt = search_gt[slot]
                center = gt[:, :2] + gt[:, 2:] / 2
                pred = torch.cat((center, gt[:, 2:]), -1)[:, None]
                outputs.append({"pred_boxes": pred,
                                "score_map": torch.zeros(batch, 1, 16, 16)})
            return outputs

    data = {"template_images": torch.zeros(1, batch, 16, 128, 128),
            "search_images": torch.zeros(slots, batch, 16, 256, 256),
            "template_anno": torch.tensor([[[.1, .1, .2, .2]] * batch]),
            "search_anno": search_gt,
            "search_frame_ids": torch.tensor([[9, 8], [4, 7], [9, 6], [2, 5]])}
    settings = SimpleNamespace(num_template=1, num_search=slots)
    cfg = SimpleNamespace(DATA=SimpleNamespace(SEARCH=SimpleNamespace(SIZE=256)),
                          MODEL=SimpleNamespace(BACKBONE=SimpleNamespace(STRIDE=16)))
    actor = SSTSAMTrackActor(ProbeNet(),
                             {"giou": giou_loss, "l1": torch.nn.functional.l1_loss,
                              "focal": lambda prediction, target: prediction.sum() * 0},
                             {"giou": 2., "l1": 5., "focal": 1.}, settings, cfg)
    predictions = actor.forward_pass(data)
    assert predictions["pred_boxes"].shape == (slots * batch, 1, 4)
    assert predictions["score_map"].shape == (slots * batch, 1, 16, 16)
    loss, stats = actor.compute_losses(predictions, data)
    assert float(loss) < 1e-6
    assert stats["IoU"] > .999


def test_runner_tracker_track_does_not_read_current_ground_truth():
    class OnlineProbe:
        def track(self, image):
            return {"target_bbox": [1., 2., 3., 4.], "score": .5}

    class GroundTruthTrap(dict):
        def __getitem__(self, key):
            raise AssertionError("online tracker accessed evaluation metadata")

        def get(self, key, default=None):
            raise AssertionError("online tracker accessed evaluation metadata")

    tracker = SSTSAMTrackTracker.__new__(SSTSAMTrackTracker)
    tracker.online = OnlineProbe()
    tracker.save_all_boxes = False
    assert tracker.track(torch.empty(16, 2, 2), GroundTruthTrap()) == {
        "target_bbox": [1., 2., 3., 4.], "score": .5}


def test_explicit_15_band_cube_uses_original_sampler_and_processing(tmp_path, monkeypatch=None):
    from copy import deepcopy
    from lib.config.sst_samtrack.config import cfg
    from lib.train.base_functions import update_settings, build_dataloaders

    hsi = tmp_path / "sample" / "HSI"
    hsi.mkdir(parents=True)
    cube = np.arange(64 * 64 * 15, dtype=np.uint16).reshape(64, 64, 15)
    for frame in range(24):
        np.save(hsi / f"{frame + 1:04d}.npy", cube + frame)
    np.savetxt(hsi / "groundtruth_rect.txt",
               np.tile(np.array([[18, 18, 15, 15]], dtype=np.float32), (24, 1)))
    if monkeypatch is None:
        import os
        os.environ["SST_HSI15_TRAIN"] = str(tmp_path)
    else:
        monkeypatch.setenv("SST_HSI15_TRAIN", str(tmp_path))
    config = deepcopy(cfg)
    config.DATA.TRAIN.DATASETS_NAME = ["HSI15"]
    config.DATA.VAL.DATASETS_NAME = ["HSI15"]
    config.DATA.SEARCH.NUMBER = 4
    config.DATA.SEARCH.SIZE = 256
    config.DATA.TRAIN.SAMPLE_PER_EPOCH = 1
    config.DATA.VAL.SAMPLE_PER_EPOCH = 1
    config.TRAIN.BATCH_SIZE = 1
    config.TRAIN.NUM_WORKER = 0
    settings = SimpleNamespace(script_name="sst_samtrack", local_rank=-1)
    update_settings(settings, config)
    loader, _ = build_dataloaders(config, settings)
    data = next(iter(loader))
    assert data["template_images"].shape == (1, 1, 15, 128, 128)
    assert data["search_images"].shape == (4, 1, 15, 256, 256), data["search_images"].shape
    assert data["search_frame_ids"].shape == (4, 1)
