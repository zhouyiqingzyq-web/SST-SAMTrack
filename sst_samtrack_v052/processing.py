"""R2b paired-view processing; uses inherited jitter, GT crop and transforms."""
import math

import numpy as np
import torch

from lib.train.data.processing import STARKProcessing
from lib.train.data.transforms import RandomHorizontalFlip_Norm
from .dual_view_geometry import box_image_to_crop, sample_fixed_context


class DualViewProcessing(STARKProcessing):
    """Produce both local and image-relative context from one search frame.

    The same post-crop augmentation roll is applied to both views of each
    search frame. The inherited joint raw-image transform still runs first.
    Actual unflipped extents and post-crop flip flags are retained for dense
    feature alignment. Only the R2b loader should instantiate this class.
    """

    def __init__(self, *args, context_side_fraction, context_output_size, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 < context_side_fraction <= 1 or context_output_size <= 0:
            raise ValueError('invalid R2b context geometry')
        self.context_side_fraction = context_side_fraction
        self.context_output_size = context_output_size
        flips = [transform for transform in self.transform['search'].transforms
                 if isinstance(transform, RandomHorizontalFlip_Norm)]
        if len(flips) != 1:
            raise ValueError('R2b requires exactly one recorded post-crop flip')
        self._search_flip = flips[0]

    def _transform_crops(self, kind, data, crops, boxes, attention,
                         masks, raw_images, jittered_boxes):
        if kind != 'search':
            return super()._transform_crops(kind, data, crops, boxes, attention,
                                            masks, raw_images, jittered_boxes)
        output = [[], [], [], []]
        context_images, context_boxes, context_att = [], [], []
        local_extents, context_extents, flips = [], [], []
        center_inside, intersects_context = [], []
        for index, (crop, box, att, raw, jittered, gt) in enumerate(zip(
                crops, boxes, attention, raw_images, jittered_boxes,
                data['search_anno'])):
            mask = None if masks is None else masks[index]
            transformed_local = self.transform['search'](
                image=crop, bbox=box, att=att, mask=mask, joint=True)
            for target, value in zip(output, transformed_local):
                target.append(value)
            flipped = bool(self._search_flip._rand_params[0])
            height, width = raw.shape[:2]
            side = math.ceil(math.sqrt(float(jittered[2] * jittered[3])) *
                             self.search_area_factor['search'])
            x1 = round(float(jittered[0] + .5 * jittered[2] - .5 * side))
            y1 = round(float(jittered[1] + .5 * jittered[3] - .5 * side))
            local_extent = torch.tensor([x1 / width, y1 / height,
                                         (x1 + side) / width, (y1 + side) / height],
                                        dtype=torch.float32)
            native = torch.from_numpy(np.ascontiguousarray(raw.transpose(2, 0, 1))).float()
            center = (jittered[:2] + .5 * jittered[2:])[None]
            context, context_extent, observed = sample_fixed_context(
                native[None], center, self.context_output_size,
                self.context_side_fraction)
            context = context[0].permute(1, 2, 0).numpy()
            context_extent = context_extent[0]
            image_xyxy = torch.cat((gt[:2], gt[:2] + gt[2:])) / gt.new_tensor(
                [width, height, width, height])
            context_xyxy = box_image_to_crop(image_xyxy, context_extent)
            context_xywh = torch.cat((context_xyxy[:2],
                                      context_xyxy[2:] - context_xyxy[:2]))
            transformed_context = self.transform['search'](
                image=context, bbox=context_xywh, att=~observed[0, 0],
                mask=torch.zeros(self.context_output_size, self.context_output_size),
                joint=True, new_roll=False)
            context_images.append(transformed_context[0])
            context_boxes.append(transformed_context[1])
            context_att.append(transformed_context[2])
            local_extents.append(local_extent)
            context_extents.append(context_extent)
            flips.append(torch.tensor(flipped))
            center_inside.append(torch.tensor(bool(((context_xyxy[:2] +
                                                    context_xyxy[2:]) * .5 >= 0).all() and
                                                   ((context_xyxy[:2] + context_xyxy[2:]) * .5 < 1).all())))
            intersects_context.append(torch.tensor(bool(
                (context_xyxy[2:] > 0).all() and (context_xyxy[:2] < 1).all())))
        data['search_context_images'] = context_images
        data['search_context_anno'] = context_boxes
        data['search_context_att'] = context_att
        data['search_local_extent'] = local_extents
        data['search_context_extent'] = context_extents
        data['search_local_flipped'] = flips
        data['search_context_flipped'] = flips
        data['search_context_center_inside'] = center_inside
        data['search_context_intersects'] = intersects_context
        return tuple(output)
