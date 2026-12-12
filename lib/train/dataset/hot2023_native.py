"""Strict native HOT2023 domain adapter for the inherited tracking sampler."""
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .base_video_dataset import BaseVideoDataset
from sst_samtrack.data import HSISequence


DOMAIN = {"RedNIR": (0, 15, 4), "VIS": (1, 16, 4), "NIR": (2, 25, 5)}


class HOT2023Native(BaseVideoDataset):
    def __init__(self, root, domain, names, scale=1023.0):
        if domain not in DOMAIN:
            raise ValueError("unknown HOT2023 spectral domain")
        domain_id, bands, cell = DOMAIN[domain]
        root = Path(root).resolve(strict=True)
        super().__init__("hot2023_" + domain.lower(), str(root))
        self.domain_id, self.bands, self.root = domain_id, bands, root
        self.sequences = []
        for name in names:
            folder = root / name
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            image_dir = folder / "img" if (folder / "img").is_dir() else folder
            frames = tuple(sorted(image_dir.glob("*.png")))
            gt = folder / "groundtruth_rect.txt"
            if not gt.is_file():
                raise FileNotFoundError(gt)
            with gt.open() as stream:
                first = stream.readline()
            boxes = np.atleast_2d(np.loadtxt(gt, dtype=np.float32,
                                             delimiter="," if "," in first else None))
            if boxes.shape[1] != 4 or len(boxes) != len(frames):
                raise ValueError("HOT2023 frame/GT mismatch: {} ({} vs {})".format(
                    folder, len(frames), len(boxes)))
            if not np.isfinite(boxes).all():
                raise ValueError("nonfinite HOT2023 box: " + str(gt))
            if ((boxes[:, 2:] > 0).all(-1)).sum() < 5:
                raise ValueError("too few visible HOT2023 boxes: " + str(gt))
            self.sequences.append(HSISequence(name, frames, torch.from_numpy(boxes),
                                              bands, cell, scale, domain_id))
        if not self.sequences:
            raise ValueError("empty HOT2023 domain split: " + str(root))
        self.sequence_list = [sequence.name for sequence in self.sequences]

    def get_name(self):
        return "hot2023_" + ("rednir", "vis", "nir")[self.domain_id]

    def get_sequence_info(self, seq_id):
        box = self.sequences[seq_id].boxes_xywh
        valid = (box[:, 2:] > 0).all(-1) & torch.isfinite(box).all(-1)
        return {"bbox": box, "valid": valid, "visible": valid.byte()}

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
