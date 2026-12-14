"""One Template–Search pair, with one set of real ordered band indices."""
from dataclasses import dataclass

import torch


@dataclass
class FeaturePack:
    hivit_search: torch.Tensor       # [B,3,256,512]
    native_search: torch.Tensor      # [B,256,128]
    vipt_search: torch.Tensor        # [B,256,128]
    sam_search: torch.Tensor         # [B,256,256]
    native_template: torch.Tensor    # [B,64,128], stable initial identity
    hivit_template: torch.Tensor     # [B,3,64,512], pair-conditioned
    vipt_template: torch.Tensor      # [B,64,128], pair-conditioned
    sam_template: torch.Tensor       # [B,64,256], pair-conditioned
    hivit_indices: torch.Tensor      # [B,3,3]
    sam_indices: torch.Tensor        # [B,3]

    def validate(self):
        b = self.hivit_search.shape[0]
        required = (
            ('hivit_search', (b, 3, 256, 512)),
            ('native_search', (b, 256, 128)),
            ('vipt_search', (b, 256, 128)),
            ('sam_search', (b, 256, 256)),
            ('native_template', (b, 64, 128)),
            ('hivit_template', (b, 3, 64, 512)),
            ('vipt_template', (b, 64, 128)),
            ('sam_template', (b, 64, 256)),
            ('hivit_indices', (b, 3, 3)),
            ('sam_indices', (b, 3)),
        )
        for name, shape in required:
            if getattr(self, name).shape != shape:
                raise ValueError(f'{name} must have shape {shape}')
        if (self.hivit_indices.dtype != torch.long or self.sam_indices.dtype != torch.long or
                (self.hivit_indices < 0).any() or (self.hivit_indices >= 25).any() or
                (self.sam_indices < 0).any() or (self.sam_indices >= 25).any()):
            raise ValueError('ordered physical band indices must be int64 in [0,25)')
        return self
