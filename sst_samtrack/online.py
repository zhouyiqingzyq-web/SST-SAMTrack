import torch
from .data import sample_baseline_crop, pad_bands, box_pixel_xyxy
from .geometry import image_to_crop
from lib.utils.box_ops import clip_box


class OnlineTracker:
    """Only initialize consumes GT; track accepts an HSI cube and no frame annotation."""
    def __init__(self, model, device="cpu", template_size=128, search_size=256, factor=4.0,
                 template_factor=2.0):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.template_size, self.search_size, self.factor = template_size, search_size, factor
        self.template_factor = template_factor
        self.template_state = self.history = self.previous = None
        self.frame_id = 0

    @torch.no_grad()
    def initialize(self, image, bbox_xywh, domain=0):
        image = image.to(self.device)
        box = box_pixel_xyxy(torch.as_tensor(bbox_xywh, dtype=image.dtype, device=self.device))
        crop, extent, _, _ = sample_baseline_crop(image, box, self.template_size, self.template_factor)
        from .data import box_crop_normalized
        local = box_crop_normalized(box, extent, image.shape[-2:])[None]
        global_box = box / box.new_tensor([image.shape[-1], image.shape[-2], image.shape[-1], image.shape[-2]])
        padded, valid = pad_bands(crop, self.model.config.c_max)
        domain_tensor = torch.tensor([domain], device=self.device)
        if getattr(self.model.config, "revision", "legacy") == "implicit_slot":
            self.template_state, self.history = self.model.encode_template(
                padded[None], band_mask=valid[None].to(self.device), domain=domain_tensor)
        else:
            self.template_state, self.history = self.model.encode_template(
                padded[None], local, valid[None].to(self.device),
                domain_tensor, crop_box_image=global_box[None])
        self.previous = box
        self.frame_id = 0
        return {"target_bbox": list(map(float, bbox_xywh))}

    @torch.no_grad()
    def track(self, image, domain=0):
        if self.previous is None:
            raise RuntimeError("initialize before track")
        image = image.to(self.device)
        previous = self.previous.clone()
        crop, extent, resize_factor, padding = sample_baseline_crop(
            image, previous, self.search_size, self.factor)
        padded, valid = pad_bands(crop, self.model.config.c_max)
        self.frame_id += 1
        r2b = getattr(self.model.config, 'experiment_stage', None) == 'r2b'
        if r2b:
            from sst_samtrack_v052.dual_view_geometry import (
                box_crop_to_image, sample_fixed_context)
            center = ((previous[:2] + previous[2:]) * .5)[None]
            wide, wide_extent, wide_observed = sample_fixed_context(
                image[None], center, self.search_size,
                self.model.config.context_side_fraction)
            wide_padded, _ = pad_bands(wide[0], self.model.config.c_max)
            output, context = self.model.forward_step(
                padded[None], self.template_state, self.history,
                valid[None].to(self.device), torch.tensor([domain], device=self.device),
                torch.tensor([self.frame_id], device=self.device),
                context_search=wide_padded[None], local_extent=extent[None],
                context_extent=wide_extent, local_valid=(~padding.bool())[None],
                context_valid=wide_observed[:, 0],
                local_flipped=torch.zeros(1, device=self.device, dtype=torch.bool),
                context_flipped=torch.zeros(1, device=self.device, dtype=torch.bool))
        else:
            output, context = self.model.forward_step(
                padded[None], self.template_state, self.history,
                valid[None].to(self.device), torch.tensor([domain], device=self.device),
                torch.tensor([self.frame_id], device=self.device))
        v06 = type(self.model).__name__ in ('SSTSAMTrackV06', 'SSTSAMTrackV061', 'SSTSAMTrackV07')
        pred = self.model.head.decode(output, use_hann=not v06)[0]
        if r2b:
            cx, cy, w, h = pred
            crop_xyxy = torch.stack((cx - .5 * w, cy - .5 * h,
                                     cx + .5 * w, cy + .5 * h))[None]
            image_xyxy = box_crop_to_image(crop_xyxy, wide_extent)[0] * pred.new_tensor(
                [image.shape[-1], image.shape[-2], image.shape[-1], image.shape[-2]])
            xywh = clip_box([float(image_xyxy[0]), float(image_xyxy[1]),
                             float(image_xyxy[2] - image_xyxy[0]),
                             float(image_xyxy[3] - image_xyxy[1])],
                            image.shape[-2], image.shape[-1], margin=10)
        else:
            cx_prev, cy_prev = (previous[0] + previous[2]) / 2, (previous[1] + previous[3]) / 2
            cx, cy, w, h = pred * (self.search_size / resize_factor)
            half_side = 0.5 * self.search_size / resize_factor
            xywh = clip_box([float(cx + cx_prev - half_side - 0.5 * w),
                             float(cy + cy_prev - half_side - 0.5 * h), float(w), float(h)],
                            image.shape[-2], image.shape[-1], margin=1 if v06 else 10)
        box = box_pixel_xyxy(torch.tensor(xywh, device=image.device, dtype=image.dtype))
        global_norm = box / box.new_tensor([image.shape[-1], image.shape[-2], image.shape[-1], image.shape[-2]])
        final_local = image_to_crop(global_norm, extent).clamp(0, 1)
        self.history = self.model.append_history(self.history, context, final_local[None], global_norm[None],
                                                 torch.tensor([self.frame_id], device=self.device), detach=True)
        self.previous = box
        return {"target_bbox": xywh, "score": float(output["score_map"].max())}
