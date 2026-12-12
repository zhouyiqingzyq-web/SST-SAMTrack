"""Explicit native HSI decoding and box/crop geometry. No RGB fallback."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import math


def read_hsi(path, bands, mosaic_cell=None, scale=65535.0):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
        if array.ndim != 3:
            raise ValueError(f"expected 3D HSI cube: {path}")
        if array.shape[-1] == bands:
            array = array.transpose(2, 0, 1)
        elif array.shape[0] != bands:
            raise ValueError(f"band count mismatch in {path}: {array.shape}")
    elif path.suffix.lower() in {".png", ".tif", ".tiff"}:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 2 or mosaic_cell is None or not (
                mosaic_cell ** 2 == bands or (mosaic_cell == 4 and bands == 15)):
            raise ValueError(f"explicit square mosaic cell required for {path}")
        h, w = raw.shape
        if h % mosaic_cell or w % mosaic_cell:
            raise ValueError(f"mosaic dimensions not divisible by cell: {path}")
        array = raw.reshape(h // mosaic_cell, mosaic_cell, w // mosaic_cell, mosaic_cell)
        array = array.transpose(1, 3, 0, 2).reshape(mosaic_cell ** 2, h // mosaic_cell, w // mosaic_cell)
        if bands == 15:
            # HOT2023 Red-NIR stores a 4x4 mosaic with the last cell unused.
            # Preserve the physical order of the first fifteen cells.
            array = array[:15]
    else:
        raise ValueError(f"unsupported HSI format: {path}")
    if array.shape[0] != bands or not np.isfinite(array).all():
        raise ValueError(f"invalid bands or nonfinite values: {path}")
    if scale <= 0:
        raise ValueError("scale must be positive and calibrated for this sensor")
    return torch.from_numpy(np.ascontiguousarray(array.astype(np.float32) / scale))


def pad_bands(image, c_max):
    c, h, w = image.shape
    if c > c_max:
        raise ValueError("c_max smaller than native band count")
    out = image.new_zeros(c_max, h, w)
    out[:c] = image
    valid = torch.arange(c_max) < c
    return out, valid


def crop_square(image, box_xyxy, output_size, factor):
    """Crop centered on an absolute pixel box; return normalized crop extent in image."""
    c, h, w = image.shape
    center = (box_xyxy[:2] + box_xyxy[2:]) / 2
    side = (box_xyxy[2:] - box_xyxy[:2]).max().clamp_min(2) * factor
    low = center - side / 2
    high = center + side / 2
    crop_box = torch.stack((low[0] / w, low[1] / h, high[0] / w, high[1] / h))
    axis = (torch.arange(output_size, device=image.device, dtype=image.dtype) + .5) / output_size
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack(((low[0] + xx * side) / w, (low[1] + yy * side) / h), -1) * 2 - 1
    crop = F.grid_sample(image[None], grid[None], padding_mode="zeros", align_corners=False)[0]
    return crop, crop_box


def sample_baseline_crop(image, box_xyxy, output_size, factor):
    """Use CSSTrack's exact sample_target geometry for native CHW cubes."""
    from lib.train.data.processing_utils import sample_target
    if image.ndim != 3:
        raise ValueError("image must be [C,H,W]")
    _, height, width = image.shape
    xywh = torch.cat((box_xyxy[:2], box_xyxy[2:] - box_xyxy[:2]))
    crop, resize_factor, padding = sample_target(
        image.detach().cpu().permute(1, 2, 0).numpy(), xywh.detach().cpu(),
        factor, output_sz=output_size)
    side = math.ceil(math.sqrt(float(xywh[2] * xywh[3])) * factor)
    x1 = round(float(xywh[0] + 0.5 * xywh[2] - 0.5 * side))
    y1 = round(float(xywh[1] + 0.5 * xywh[3] - 0.5 * side))
    extent = image.new_tensor([x1 / width, y1 / height,
                               (x1 + side) / width, (y1 + side) / height])
    crop = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))).to(image.device)
    return crop, extent, resize_factor, torch.from_numpy(padding).to(image.device)


@dataclass(frozen=True)
class HSISequence:
    name: str
    frames: tuple
    boxes_xywh: torch.Tensor
    bands: int
    mosaic_cell: int | None
    scale: float
    domain: int = 0
    annotation_scale: float = 1.0

    def frame(self, index):
        return read_hsi(self.frames[index], self.bands, self.mosaic_cell, self.scale)


def discover_sequences(root, bands, mosaic_cell=None, scale=65535.0, domain=0, annotation_scale=1.0,
                       errors=None):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    sequences = []
    for folder in sorted(root.iterdir()):
        hsi = folder / "HSI"
        gt = hsi / "groundtruth_rect.txt"
        if not gt.is_file():
            hsi = folder / "imgs"
            gt = folder / "groundtruth_rect.txt"
            if not gt.is_file():
                continue
        frames = tuple(sorted(p for p in hsi.iterdir() if p.suffix.lower() in {".png", ".tif", ".tiff", ".npy"}))
        with gt.open() as file:
            first_line = file.readline()
        separator = "," if "," in first_line else None
        boxes = np.loadtxt(gt, dtype=np.float32, delimiter=separator) / annotation_scale
        boxes = np.atleast_2d(boxes)
        if boxes.shape[1] != 4 or len(frames) != len(boxes):
            message = f"frame/GT mismatch: {folder}, frames={len(frames)}, boxes={len(boxes)}"
            if errors is None:
                raise ValueError(message)
            errors.append(message)
            continue
        sequences.append(HSISequence(folder.name, frames, torch.from_numpy(boxes), bands, mosaic_cell, scale, domain,
                                     annotation_scale))
    if not sequences:
        raise ValueError(f"no sequence/HSI/groundtruth_rect.txt under {root}")
    return sequences


def box_pixel_xyxy(xywh):
    return torch.cat((xywh[:2], xywh[:2] + xywh[2:]))


def box_crop_normalized(box_pixel, crop_box_image, image_hw):
    h, w = image_hw
    normalized = box_pixel / box_pixel.new_tensor([w, h, w, h])
    from .geometry import image_to_crop
    return image_to_crop(normalized, crop_box_image)


class OracleClipDataset(torch.utils.data.Dataset):
    """Training sampler with GT centered crops; does not represent online rollout."""
    def __init__(self, sequences, c_max=25, clip_length=3, template_size=128, search_size=256, factor=4.0):
        self.sequences = sequences
        self.c_max, self.clip_length = c_max, clip_length
        self.template_size, self.search_size, self.factor = template_size, search_size, factor
        self.indices = [(s, t) for s, seq in enumerate(sequences) for t in range(len(seq.frames) - clip_length)]

    def __len__(self): return len(self.indices)

    def __getitem__(self, index):
        seq_index, start = self.indices[index]
        seq = self.sequences[seq_index]
        first = seq.frame(start)
        init_box = box_pixel_xyxy(seq.boxes_xywh[start])
        z, z_extent = crop_square(first, init_box, self.template_size, 2.0)
        z_box = box_crop_normalized(init_box, z_extent, first.shape[-2:])
        searches, targets, extents = [], [], []
        for t in range(start + 1, start + 1 + self.clip_length):
            image = seq.frame(t)
            target = box_pixel_xyxy(seq.boxes_xywh[t])
            crop, extent = crop_square(image, target, self.search_size, self.factor)
            searches.append(pad_bands(crop, self.c_max)[0])
            targets.append(box_crop_normalized(target, extent, image.shape[-2:]))
            extents.append(extent)
        template, valid = pad_bands(z, self.c_max)
        return dict(template=template, searches=torch.stack(searches), template_box=z_box,
                    band_mask=valid, domain=torch.tensor(seq.domain),
                    frame_ids=torch.arange(start + 1, start + 1 + self.clip_length),
                    targets=torch.stack(targets), crop_extents=torch.stack(extents))
