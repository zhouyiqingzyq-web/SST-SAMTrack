"""Minimal decoupled center/scale feedback for the R0d ablation."""
import torch
from torch import nn


class DecoupledScaleFeedback(nn.Module):
    def __init__(self, channels=512, hidden=128):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GELU(),
                                  nn.Conv2d(hidden, 2, 1))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, grid, size_map):
        correction = 0.10 * torch.tanh(self.proj(grid))
        return (size_map + correction).clamp(1e-4, 1.0), correction


class DecoupledCenterHead(nn.Module):
    """Drop-in CenterHead wrapper; preserves the inherited predictor API."""
    def __init__(self, base_head):
        super().__init__()
        self.base = base_head
        self.feedback = DecoupledScaleFeedback()

    @property
    def predictor(self):
        return self.base.predictor

    def forward(self, x):
        output = self.base(x)
        output['size_map'], output['scale_residual'] = self.feedback(x, output['size_map'])
        output['pred_boxes'] = self.predictor.cal_bbox(output['score_map'],
                                                       output['size_map'],
                                                       output['offset_map'])
        return output

    def decode(self, output, use_hann=True):
        return self.base.decode(output, use_hann=use_hann)
