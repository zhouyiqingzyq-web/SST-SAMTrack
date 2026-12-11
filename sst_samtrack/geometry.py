import torch
import torch.nn.functional as F


def cxcywh_to_xyxy(box):
    c, s = box[..., :2], box[..., 2:]
    return torch.cat((c - s / 2, c + s / 2), dim=-1)


def xyxy_to_cxcywh(box):
    lo, hi = box[..., :2], box[..., 2:]
    return torch.cat(((lo + hi) / 2, hi - lo), dim=-1)


def xywh_to_xyxy(box):
    return torch.cat((box[..., :2], box[..., :2] + box[..., 2:]), dim=-1)


def clipped_xyxy(box):
    lo = box[..., :2].clamp(0, 1)
    hi = box[..., 2:].clamp(0, 1)
    return torch.cat((torch.minimum(lo, hi), torch.maximum(lo, hi)), dim=-1)


def roi_grid_pool(feature, boxes_xyxy, size=2):
    """Adaptive ROIAlign-style pooling with aligned=True, spatial_scale=1."""
    b, c, h, w = feature.shape
    if boxes_xyxy.shape != (b, 4):
        raise ValueError("ROI boxes must be [B,4]")
    boxes = clipped_xyxy(boxes_xyxy)
    outputs = []
    for index in range(b):
        x1, y1, x2, y2 = boxes[index] * boxes.new_tensor([w, h, w, h]) - .5
        bin_w, bin_h = (x2 - x1) / size, (y2 - y1) / size
        samples_w = max(1, int(torch.ceil(bin_w.detach()).item()))
        samples_h = max(1, int(torch.ceil(bin_h.detach()).item()))
        y_steps = torch.arange(size * samples_h, device=feature.device, dtype=feature.dtype)
        x_steps = torch.arange(size * samples_w, device=feature.device, dtype=feature.dtype)
        yy = y1 + (torch.div(y_steps, samples_h, rounding_mode="floor") +
                   (y_steps.remainder(samples_h) + .5) / samples_h) * bin_h
        xx = x1 + (torch.div(x_steps, samples_w, rounding_mode="floor") +
                   (x_steps.remainder(samples_w) + .5) / samples_w) * bin_w
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
        grid = torch.stack(((grid_x + .5) / w * 2 - 1, (grid_y + .5) / h * 2 - 1), -1)[None]
        sampled = F.grid_sample(feature[index:index + 1], grid, mode="bilinear",
                                padding_mode="border", align_corners=False)
        sampled = sampled.reshape(1, c, size, samples_h, size, samples_w).mean((3, 5))
        outputs.append(sampled.flatten(2).transpose(1, 2))
    return torch.cat(outputs, 0)


def image_to_crop(box_xyxy, crop_xyxy):
    origin = crop_xyxy[..., :2]
    size = (crop_xyxy[..., 2:] - origin).clamp_min(1e-6)
    return (box_xyxy - torch.cat((origin, origin), -1)) / torch.cat((size, size), -1)


def crop_to_image(box_xyxy, crop_xyxy):
    origin = crop_xyxy[..., :2]
    size = crop_xyxy[..., 2:] - origin
    return box_xyxy * torch.cat((size, size), -1) + torch.cat((origin, origin), -1)
