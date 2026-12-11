"""Thin adapter for the inherited CSSTrack CenterPredictor and localization loss."""
import torch
from torch import nn
import torch.nn.functional as F

from lib.models.layers.head import CenterPredictor
from lib.test.utils.hann import hann2d
from lib.utils.box_ops import giou_loss
from lib.utils.focal_loss import FocalLoss
from lib.utils.heapmap_utils import generate_heatmap

from .geometry import cxcywh_to_xyxy


class CenterHead(nn.Module):
    def __init__(self, dim=256, hidden=256, feat_sz=16):
        super().__init__()
        self.predictor = CenterPredictor(inplanes=dim, channel=hidden, feat_sz=feat_sz, stride=16)

    def forward(self, x):
        score, boxes, size, offset = self.predictor(x)
        return dict(score_map=score, size_map=size, offset_map=offset, pred_boxes=boxes)

    def decode(self, output, use_hann=True):
        score = output["score_map"]
        if use_hann:
            window = hann2d(torch.tensor(score.shape[-2:])).to(score.device, score.dtype)
            score = score * window
        return self.predictor.cal_bbox(score, output["size_map"], output["offset_map"])


def center_loss(outputs, target_xyxy):
    """CSSTrack's focal/GIoU/L1 localization terms, without its model-specific cg loss."""
    score = outputs["score_map"]
    feature_size = score.shape[-1]
    if score.shape[-2] != feature_size:
        raise ValueError("CenterPredictor requires a square feature map")
    gt_xywh = torch.cat((target_xyxy[:, :2], target_xyxy[:, 2:] - target_xyxy[:, :2]), -1)
    heat = generate_heatmap(gt_xywh.unsqueeze(0), feature_size * 16, 16)[-1].unsqueeze(1)
    pred = cxcywh_to_xyxy(outputs["pred_boxes"])
    gt = target_xyxy.clamp(0, 1)
    giou, iou = giou_loss(pred, gt)
    l1 = F.l1_loss(pred, gt)
    focal = FocalLoss()(score, heat)
    loss = 2 * giou + 5 * l1 + focal
    return loss, dict(giou=float(giou.detach()), l1=float(l1.detach()),
                      location=float(focal.detach()), iou=float(iou.detach().mean()))
