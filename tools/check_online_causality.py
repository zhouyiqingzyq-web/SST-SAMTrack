"""Real-sequence prefix invariance for the causal online tracker."""
import argparse
import torch

from lib.config.sst_samtrack.config import cfg, model_config_from_cfg, update_config_from_file
from sst_samtrack.data import discover_sequences
from sst_samtrack.model import SSTSAMTrack
from sst_samtrack.online import OnlineTracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    update_config_from_file(args.config)
    sequences = discover_sequences(args.data_root, bands=16, mosaic_cell=4,
                                   scale=cfg.DATA.NATIVE_SCALE)
    sequence = next(s for s in sequences if s.name == args.sequence)
    if len(sequence.frames) < 4:
        raise ValueError("at least four frames required")
    model = SSTSAMTrack(model_config_from_cfg(cfg))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["net"], strict=True)
    trackers = [OnlineTracker(model, template_size=cfg.TEST.TEMPLATE_SIZE,
                              search_size=cfg.TEST.SEARCH_SIZE,
                              factor=cfg.TEST.SEARCH_FACTOR,
                              template_factor=cfg.TEST.TEMPLATE_FACTOR) for _ in range(2)]
    first = sequence.frame(0)
    initial = sequence.boxes_xywh[0].tolist()
    for tracker in trackers:
        tracker.initialize(first, initial)
    original = [sequence.frame(i) for i in range(1, 4)]
    altered = [original[0], original[1], torch.zeros_like(original[2])]
    with torch.no_grad():
        a = [trackers[0].track(frame)["target_bbox"] for frame in original]
        b = [trackers[1].track(frame)["target_bbox"] for frame in altered]
    assert a[:2] == b[:2], "future image changed an earlier online output"
    for tracker in trackers:
        assert len(tracker.history.recent) <= cfg.MODEL.SST.HISTORY
        assert tracker.history.anchor.frame_id.item() == -1
        assert all(entry.frame_id.item() < tracker.frame_id + 1 for entry in tracker.history.recent)
    print("PASS real-sequence prefix invariant for frames 1-2 when frame 3 is changed")
    print("sequence:", sequence.name, "frames:", len(sequence.frames), "history:", len(trackers[0].history.recent))


if __name__ == "__main__":
    main()
