"""Real-sequence prefix invariance for the causal online tracker."""
import argparse
import torch

from lib.config.sst_samtrack.config import cfg, update_config_from_file
from sst_samtrack.data import discover_sequences
from sst_samtrack.model import SSTSAMTrack
from sst_samtrack.online import OnlineTracker
from sst_samtrack.pretrained import model_config_from_resume


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA causal test requested but no usable GPU is visible")
    update_config_from_file(args.config)
    sequences = discover_sequences(args.data_root, bands=16, mosaic_cell=4,
                                   scale=cfg.DATA.NATIVE_SCALE)
    sequence = next(s for s in sequences if s.name == args.sequence)
    if len(sequence.frames) < 4:
        raise ValueError("at least four frames required")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if cfg.MODEL.V03.ENABLED:
        from sst_samtrack_v03.model import SSTSAMTrackV03
        from sst_samtrack_v03.config import model_config_from_checkpoint
        if state.get("net_type") != "SSTSAMTrackV03":
            raise ValueError("v0.3 causal check requires a v0.3 checkpoint")
        model = SSTSAMTrackV03(model_config_from_checkpoint(state), cfg,
                                initialize_pretrained=False)
        history_length = cfg.MODEL.V03.HISTORY
    else:
        model = SSTSAMTrack(model_config_from_resume(args.checkpoint, cfg),
                            initialize_pretrained=False)
        history_length = cfg.MODEL.SST.HISTORY
    model.load_state_dict(state["net"], strict=True)
    trackers = [OnlineTracker(model, device=torch.device(args.device),
                              template_size=cfg.TEST.TEMPLATE_SIZE,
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
        assert len(tracker.history.recent) <= history_length
        assert tracker.history.anchor.frame_id.item() == -1
        assert all(entry.frame_id.item() < tracker.frame_id + 1 for entry in tracker.history.recent)
    print("PASS real-sequence prefix invariant for frames 1-2 when frame 3 is changed")
    print("sequence:", sequence.name, "frames:", len(sequence.frames), "history:", len(trackers[0].history.recent))


if __name__ == "__main__":
    main()
