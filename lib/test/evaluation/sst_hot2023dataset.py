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
        elif split in ("development", "v051_development"):
            manifest_path = os.environ.get("SST_V051_MANIFEST" if split == "v051_development" else "SST_V07_MANIFEST")
            if not manifest_path:
                raise ValueError("development manifest environment variable is required")
            self.manifest = json.loads(Path(manifest_path).read_text())
            root = Path(self.manifest["root"])
            expected_protocol = ('v051_internal_development' if split == 'v051_development'
                                 else 'internal_development')
            if (self.manifest.get('protocol') != expected_protocol or
                    not root.is_dir() or root.name != 'training' or
                    root.resolve() == Path(self.manifest['validation_root']).resolve()):
                raise ValueError('development must come only from official training')
            for sensor in DOMAIN:
                entry = self.manifest['domains'][sensor]
                training_names = set(entry['train'])
                development_names = set(entry['development'])
                available = {item.name for item in (root / ('HSI-' + sensor)).iterdir()
                             if item.is_dir()}
                if (not development_names or training_names & development_names or
                        training_names | development_names != available or
                        len(entry['train']) != len(training_names) or
                        len(entry['development']) != len(development_names)):
                    raise ValueError('train/development manifest partition is invalid')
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
                     if self.manifest is None else self.manifest["domains"][domain][
                         'development' if self.split in ('development', 'v051_development') else 'val'])
            dataset = HOT2023Native(folder, domain, names, scale=1023.0)
            for item in dataset.sequences:
                name = domain.lower() + "__" + item.name if self.domain == "ALL" else item.name
                result.append(Sequence(name, [str(path) for path in item.frames],
                                       "sst_hot2023_" + ("internal_" if self.split == "internal" else
                                                          "v051_development_" if self.split == "v051_development" else
                                                          "development_" if self.split == "development" else "") + domain.lower(),
                                       item.boxes_xywh.numpy()))
        return result
