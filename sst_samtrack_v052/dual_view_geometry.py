"""R2b shared-image-coordinate geometry for the wide dense prediction grid.

Crop extents are normalized image xyxy, including out-of-image padding. The
local view is resampled at context grid cell centres. No predicted box or
confidence score is consumed by this feature-alignment operation.
"""
import torch
import torch.nn.functional as F


def image_grid_in_crop(extent, output_hw, horizontal_flip=None):
    """Return image-coordinate cell centres for a [B,4] crop extent."""
    if extent.ndim != 2 or extent.shape[1] != 4:
        raise ValueError('extent must be [B,4] normalized image xyxy')
    if not bool(torch.all(extent[:, 2:] > extent[:, :2])):
        raise ValueError('crop extents must have positive size')
    height, width = output_hw
    if height <= 0 or width <= 0:
        raise ValueError('output grid must have positive height and width')
    yy = (torch.arange(height, device=extent.device, dtype=extent.dtype) + .5) / height
    xx = (torch.arange(width, device=extent.device, dtype=extent.dtype) + .5) / width
    y, x = torch.meshgrid(yy, xx, indexing='ij')
    unit = torch.stack((x, y), dim=-1)[None]
    if horizontal_flip is not None:
        if horizontal_flip.shape != (extent.shape[0],):
            raise ValueError('horizontal_flip must be [B]')
        flipped_x = torch.where(horizontal_flip.bool()[:, None, None],
                                1 - unit[..., 0], unit[..., 0])
        unit = torch.stack((flipped_x, unit[..., 1].expand_as(flipped_x)), -1)
    return extent[:, None, None, :2] + unit * (
        extent[:, None, None, 2:] - extent[:, None, None, :2])


def fixed_context_extent(center_xy, image_hw, side_fraction):
    """Image-relative context square centred at `center_xy` in pixel units.

    The side depends on image geometry alone, never on a previous box size.
    Crop extents may cross the image boundary; padding is represented later
    by the observed-pixel mask.
    """
    if center_xy.ndim != 2 or center_xy.shape[1] != 2:
        raise ValueError('context centres must be [B,2] pixel xy')
    height, width = image_hw
    if height <= 0 or width <= 0 or not 0 < side_fraction <= 1:
        raise ValueError('invalid image geometry or context side fraction')
    side = max(height, width) * side_fraction
    low = center_xy - side * .5
    high = center_xy + side * .5
    extent = torch.cat((low, high), -1) / center_xy.new_tensor(
        [width, height, width, height])
    return extent


def sample_fixed_context(image, center_xy, output_size, side_fraction):
    """Sample an HSI context view and explicit observed-pixel mask.

    `image` is [B,C,H,W], `center_xy` is [B,2] pixel xy. The result is a
    fixed [B,C,S,S] cube, normalized-image extent and [B,1,S,S] mask.
    """
    if image.ndim != 4 or center_xy.shape != (image.shape[0], 2):
        raise ValueError('context image and centres have inconsistent shapes')
    if output_size <= 0:
        raise ValueError('context output size must be positive')
    extent = fixed_context_extent(center_xy, image.shape[-2:], side_fraction)
    image_grid = image_grid_in_crop(extent, (output_size, output_size))
    observed = ((image_grid >= 0) & (image_grid <= 1)).all(-1).unsqueeze(1)
    cube = F.grid_sample(image, image_grid.mul(2).sub(1),
                         mode='bilinear', padding_mode='zeros',
                         align_corners=False)
    return cube * observed.to(cube.dtype), extent, observed


def align_local_to_context(local, local_extent, context_extent, context_hw,
                           local_valid=None, local_flipped=None,
                           context_flipped=None):
    """Return aligned local features and a [B,1,Hc,Wc] availability mask.

    `local_valid` is one for observed image pixels, zero for padded pixels.
    The returned mask excludes context cells outside the local crop and cells
    whose sampled local source is padded. It is geometric availability only.
    """
    if local.ndim != 4 or local_extent.shape != (local.shape[0], 4) or \
            context_extent.shape != (local.shape[0], 4):
        raise ValueError('local features/extents have inconsistent batch shapes')
    if local_valid is not None and local_valid.shape != (local.shape[0], 1, *local.shape[-2:]):
        raise ValueError('local_valid must be [B,1,Hl,Wl]')
    if not bool(torch.all(local_extent[:, 2:] > local_extent[:, :2])):
        raise ValueError('local extent must have positive size')
    image_grid = image_grid_in_crop(context_extent, context_hw, context_flipped)
    local_xy = (image_grid - local_extent[:, None, None, :2]) / (
        local_extent[:, None, None, 2:] - local_extent[:, None, None, :2])
    if local_flipped is not None:
        if local_flipped.shape != (local.shape[0],):
            raise ValueError('local_flipped must be [B]')
        flipped_x = torch.where(local_flipped.bool()[:, None, None],
                                1 - local_xy[..., 0], local_xy[..., 0])
        local_xy = torch.stack((flipped_x, local_xy[..., 1]), -1)
    inside_local = ((local_xy >= 0) & (local_xy <= 1)).all(dim=-1).unsqueeze(1)
    grid = local_xy.mul(2).sub(1)
    aligned = F.grid_sample(local, grid, mode='bilinear', padding_mode='zeros',
                            align_corners=False)
    if local_valid is None:
        availability = inside_local
    else:
        sampled_valid = F.grid_sample(local_valid.to(local.dtype), grid,
                                      mode='nearest', padding_mode='zeros',
                                      align_corners=False)
        availability = inside_local & (sampled_valid > .5)
    return aligned * availability.to(aligned.dtype), availability


def box_image_to_crop(box_image_xyxy, extent):
    """Map normalized-image xyxy to a context crop's normalized xyxy."""
    if box_image_xyxy.shape != extent.shape or extent.shape[-1] != 4:
        raise ValueError('box and extent must have matching [...,4] shapes')
    size = extent[..., 2:] - extent[..., :2]
    if not bool(torch.all(size > 0)):
        raise ValueError('crop extent must have positive size')
    return (box_image_xyxy - torch.cat((extent[..., :2], extent[..., :2]), -1)) / \
        torch.cat((size, size), -1)


def box_crop_to_image(box_crop_xyxy, extent):
    """Inverse of box_image_to_crop; retain out-of-crop positions."""
    if box_crop_xyxy.shape != extent.shape or extent.shape[-1] != 4:
        raise ValueError('box and extent must have matching [...,4] shapes')
    size = extent[..., 2:] - extent[..., :2]
    if not bool(torch.all(size > 0)):
        raise ValueError('crop extent must have positive size')
    return box_crop_xyxy * torch.cat((size, size), -1) + \
        torch.cat((extent[..., :2], extent[..., :2]), -1)
