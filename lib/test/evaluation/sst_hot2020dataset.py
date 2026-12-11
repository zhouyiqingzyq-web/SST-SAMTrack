"""Native 16-band HOT2020 split using the original Sequence evaluation contract."""
from pathlib import Path

from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from sst_samtrack.data import discover_sequences


class SSTHOT2020Dataset(BaseDataset):
    def __init__(self):
        super().__init__()
        root = Path(self.env_settings.hot2020_path)
        self.sequences = discover_sequences(root, bands=16, mosaic_cell=4, scale=1023.0)

    def get_sequence_list(self):
        return SequenceList([
            Sequence(seq.name, [str(frame) for frame in seq.frames], "sst_hot2020",
                     seq.boxes_xywh.numpy()) for seq in self.sequences
        ])
