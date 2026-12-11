"""Native 15/25-band sequence adapter for inherited CSSTrack sampling/processing."""
from collections import OrderedDict

import torch

from .base_video_dataset import BaseVideoDataset
from sst_samtrack.data import discover_sequences


class HSISequenceNative(BaseVideoDataset):
    def __init__(self, root, bands, mosaic_cell, scale, annotation_scale=1.0):
        if bands not in (15, 25):
            raise ValueError("this adapter supports native 15 or 25 bands")
        if bands == 15 and mosaic_cell is not None:
            raise ValueError("15-band input requires an explicit cube, not a square mosaic")
        if bands == 25 and mosaic_cell != 5:
            raise ValueError("25-band mosaic requires a 5x5 cell")
        super().__init__("hsi_native", root)
        self.sequences = discover_sequences(root, bands, mosaic_cell,
                                            scale=scale, annotation_scale=annotation_scale)
        self.sequence_list = [sequence.name for sequence in self.sequences]

    def get_name(self):
        return "hsi_native"

    def get_sequence_info(self, seq_id):
        box = self.sequences[seq_id].boxes_xywh
        valid = (box[:, 2] > 0) & (box[:, 3] > 0) & torch.isfinite(box).all(-1)
        return {"bbox": box, "valid": valid, "visible": valid.clone().byte()}

    def get_frames(self, seq_id, frame_ids, anno=None):
        sequence = self.sequences[seq_id]
        frames = [sequence.frame(index).permute(1, 2, 0).numpy() for index in frame_ids]
        if anno is None:
            anno = self.get_sequence_info(seq_id)
        annotations = {key: [value[index].clone() for index in frame_ids]
                       for key, value in anno.items()}
        metadata = OrderedDict((key, None) for key in
                               ("object_class_name", "motion_class", "major_class",
                                "root_class", "motion_adverb"))
        return frames, annotations, metadata
