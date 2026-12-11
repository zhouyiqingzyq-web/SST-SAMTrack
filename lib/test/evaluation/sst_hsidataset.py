"""Strict native 15/25-band dataset registration for inherited evaluation."""
import os

from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from sst_samtrack.data import discover_sequences


class SSTHSIDataset(BaseDataset):
    def __init__(self, bands):
        super().__init__()
        if bands == 15:
            root = os.environ.get("SST_HSI15_TEST")
            mosaic_cell = None
            annotation_scale = float(os.environ.get("SST_HSI15_ANNOTATION_SCALE", "1"))
        elif bands == 25:
            root = os.environ.get("SST_IMEC25_TEST")
            mosaic_cell = 5
            annotation_scale = 5.0
        else:
            raise ValueError("expected 15 or 25 bands")
        if not root:
            raise ValueError(f"native {bands}-band test root environment variable is required")
        self.bands = bands
        self.sequences = discover_sequences(root, bands, mosaic_cell,
                                            scale=1.0, annotation_scale=annotation_scale)

    def get_sequence_list(self):
        dataset_name = f"sst_hsi{self.bands}" if self.bands == 15 else "sst_imec25"
        return SequenceList([
            Sequence(sequence.name, [str(path) for path in sequence.frames],
                     dataset_name, sequence.boxes_xywh.numpy()) for sequence in self.sequences
        ])
