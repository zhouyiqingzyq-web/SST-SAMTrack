"""Official HOT2023 validation domains for the inherited evaluation runner."""
import os
import json
from pathlib import Path

from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from lib.train.dataset.hot2023_native import HOT2023Native, DOMAIN


class SSTHOT2023Dataset(BaseDataset):
    def __init__(self, domain, split="official"):
        super().__init__()
        if domain not in DOMAIN and domain != "ALL":
            raise ValueError("unknown HOT2023 evaluation domain")
        if split == "official":
            root = Path(os.environ.get("SST_HOT2023_VALIDATION", ""))
            if not root.is_dir() or root.name != "validation":
                raise ValueError("SST_HOT2023_VALIDATION must be the official validation directory")
            self.manifest = None
        elif split == "internal":
            manifest_path = os.environ.get("SST_V04_MANIFEST")
            if not manifest_path:
                raise ValueError("SST_V04_MANIFEST is required for internal validation")
            self.manifest = json.loads(Path(manifest_path).read_text())
            root = Path(self.manifest["root"])
            if not root.is_dir() or root.name != "training":
                raise ValueError("internal validation must come from official training")
        else:
            raise ValueError("unknown HOT2023 evaluation split")
        self.domain = domain
        self.split = split
        self.root = root.resolve()

    def get_sequence_list(self):
        result = SequenceList()
        domains = DOMAIN if self.domain == "ALL" else (self.domain,)
        for domain in domains:
            folder = self.root / ("HSI-" + domain)
            names = (sorted(path.name for path in folder.iterdir() if path.is_dir())
                     if self.manifest is None else self.manifest["domains"][domain]["val"])
            dataset = HOT2023Native(folder, domain, names, scale=1023.0)
            for item in dataset.sequences:
                name = domain.lower() + "__" + item.name if self.domain == "ALL" else item.name
                result.append(Sequence(name, [str(path) for path in item.frames],
                                       "sst_hot2023_" + ("internal_" if self.split == "internal" else "") + domain.lower(),
                                       item.boxes_xywh.numpy()))
        return result
