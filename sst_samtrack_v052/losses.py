"""R1b direct supervision at the legal GT center cell, used only in training."""
import torch
import torch.nn.functional as F
from lib.utils.heapmap_utils import generate_heatmap


def _positive_cells(gt_xywh, height, width):
    center = gt_xywh[:, :2] + gt_xywh[:, 2:] / 2
    valid = torch.isfinite(gt_xywh).all(-1) & (gt_xywh[:, 2:] > 0).all(-1)
    valid &= (center >= 0).all(-1) & (center < 1).all(-1)
    selected = torch.nonzero(valid, as_tuple=False).flatten()
    scaled = center[selected] * center.new_tensor([width, height])
    cell = scaled.round().long()
    cell[:, 0].clamp_(0, width - 1)
    cell[:, 1].clamp_(0, height - 1)
    return selected, scaled, cell


def positive_center_heatmap(gt_xywh, patch_size, stride):
    """Use inherited Gaussian targets, including a legal clipped edge peak."""
    side = patch_size // stride
    selected, _, cell = _positive_cells(gt_xywh, side, side)
    heat = gt_xywh.new_zeros((gt_xywh.shape[0], 1, side, side))
    if selected.numel():
        heat[selected] = generate_heatmap(gt_xywh[selected].unsqueeze(0),
                                          patch_size, stride)[-1].unsqueeze(1)
        heat[selected, 0, cell[:, 1], cell[:, 0]] = 1
    return heat


def positive_cell_size_offset_loss(size_map, offset_map, gt_xywh):
    if size_map.ndim != 4 or size_map.shape != offset_map.shape or size_map.shape[1] != 2:
        raise ValueError('size and offset maps must both be [BT,2,H,W]')
    batch, _, height, width = size_map.shape
    if gt_xywh.shape != (batch, 4):
        raise ValueError('GT box and score map slot ordering differ')
    selected, scaled, cell = _positive_cells(gt_xywh, height, width)
    if not selected.numel():
        return (size_map.sum() + offset_map.sum()) * 0, 0
    # The inherited CenterNet heatmap uses round(), so supervise the same
    # score-map peak. Offsets may be negative and are unconstrained by Head.
    index = (cell[:, 1] * width + cell[:, 0])[:, None, None].expand(-1, 2, 1)
    predicted_size = size_map[selected].flatten(2).gather(2, index).squeeze(-1)
    predicted_offset = offset_map[selected].flatten(2).gather(2, index).squeeze(-1)
    target_size = gt_xywh[selected, 2:]
    target_offset = scaled - cell.to(scaled.dtype)
    loss = F.smooth_l1_loss(predicted_size, target_size) + F.smooth_l1_loss(
        predicted_offset, target_offset)
    return loss, int(selected.numel())
