"""CSSTrack Actor contract with all-search SST-SAMTrack forward and standard losses."""
import torch
import torch.nn.functional as F

from .base_actor import BaseActor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
from lib.utils.heapmap_utils import generate_heatmap


class SSTSAMTrackActor(BaseActor):
    def __init__(self, net, objective, loss_weight, settings, cfg):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.cfg = cfg

    def __call__(self, data):
        predictions = self.forward_pass(data)
        return self.compute_losses(predictions, data)

    def forward_pass(self, data):
        if self.settings.num_template != 1:
            raise ValueError("SST-SAMTrack currently requires one template")
        template = data["template_images"][0]
        searches = data["search_images"].permute(1, 0, 2, 3, 4)
        batch, slots, channels = searches.shape[:3]
        if template.shape[1] != channels:
            raise ValueError("template/search native band count differs")
        if slots != self.settings.num_search:
            raise ValueError("search slot count changed in the dataloader")
        c_max = self.net.module.config.c_max if hasattr(self.net, "module") else self.net.config.c_max
        if channels > c_max:
            raise ValueError("native channel count exceeds c_max")
        is_v05 = bool(self.cfg.MODEL.V05.ENABLED)
        is_v051 = bool(self.cfg.MODEL.V051.ENABLED)
        is_v052 = bool(self.cfg.MODEL.V052.ENABLED)
        is_v06 = bool(self.cfg.MODEL.V06.ENABLED)
        is_v061 = bool(self.cfg.MODEL.V061.ENABLED)
        is_v07 = bool(self.cfg.MODEL.V07.ENABLED)
        is_v04 = bool(self.cfg.MODEL.V04.ENABLED) or is_v05 or is_v051 or is_v052 or is_v06 or is_v061 or is_v07
        if is_v04:
            if channels != c_max or 'band_mask' not in data or 'domain_id' not in data:
                raise ValueError('v0.4 requires pre-collation padding and domain metadata')
            band_mask = data['band_mask'].squeeze(0).bool()
            domain = data['domain_id'].squeeze(0).long()
            if band_mask.shape != (batch, c_max) or domain.shape != (batch,):
                raise ValueError('v0.4 per-sample band/domain layout mismatch')
        else:
            if channels < c_max:
                template = F.pad(template, (0, 0, 0, 0, 0, c_max - channels))
                searches = F.pad(searches, (0, 0, 0, 0, 0, c_max - channels))
            band_mask = torch.arange(c_max, device=template.device)[None] < channels
            band_mask = band_mask.expand(batch, -1)
            domain = torch.zeros(batch, device=template.device, dtype=torch.long)
        ids = data.get("search_frame_ids")
        if ids is not None:
            ids = ids.permute(1, 0).long()
        if is_v04 and self.cfg.MODEL.V04.REVISION == "implicit_slot":
            if is_v052 and self.cfg.MODEL.V052.EXPERIMENT_STAGE == 'r2b':
                required = ('search_context_images', 'search_local_extent',
                            'search_context_extent', 'search_att',
                            'search_context_att', 'search_local_flipped',
                            'search_context_flipped', 'search_context_anno')
                if any(name not in data for name in required):
                    raise ValueError('R2b paired-view loader metadata is incomplete')
                output = self.net(
                    template, searches, band_mask=band_mask,
                    domain=domain, frame_ids=ids,
                    context_searches=data['search_context_images'].permute(1, 0, 2, 3, 4),
                    local_extents=data['search_local_extent'].permute(1, 0, 2),
                    context_extents=data['search_context_extent'].permute(1, 0, 2),
                    local_valid=~data['search_att'].permute(1, 0, 2, 3).bool(),
                    context_valid=~data['search_context_att'].permute(1, 0, 2, 3).bool(),
                    local_flipped=data['search_local_flipped'].permute(1, 0),
                    context_flipped=data['search_context_flipped'].permute(1, 0))
            else:
                output = self.net(template, searches, band_mask=band_mask,
                                  domain=domain, frame_ids=ids)
        else:
            z_xywh = data["template_anno"][0]
            z_xyxy = box_xywh_to_xyxy(z_xywh)
            output = self.net(template, searches, z_xyxy, band_mask, domain, frame_ids=ids)
        pred_boxes = torch.cat([part["pred_boxes"].reshape(batch, -1, 4) for part in output], 0)
        result = {"pred_boxes": pred_boxes,
                  "score_map": torch.cat([part["score_map"] for part in output], 0)}
        if is_v05 or is_v051 or is_v052 or is_v06 or is_v061 or is_v07:
            result['size_map'] = torch.cat([part['size_map'] for part in output], 0)
            result['offset_map'] = torch.cat([part['offset_map'] for part in output], 0)
            if (is_v05 or is_v051 or is_v052) and self.cfg.MODEL.V05.SPECTRAL_MATCH:
                result['spectral_response'] = torch.cat([part['spectral_response'] for part in output], 0)
            if is_v07 and self.cfg.MODEL.V07.SPECTRAL_MATCH:
                result['spectral_response'] = torch.cat([part['spectral_response'] for part in output], 0)
            if is_v06 and self.cfg.MODEL.V06.STAGE in ('p2_nsra', 'p3_bssa', 'p4_cstp', 'full'):
                result['cg_loss'] = output[0]['cg_loss']
            if is_v051 and self.cfg.MODEL.V051.GROUP_MODE == 'css_pair_dynamic':
                result['cg_loss'] = output[0]['cg_loss']
            if is_v061 or is_v07:
                result['cg_loss'] = output[0]['cg_loss']
        return result

    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        is_v052 = bool(self.cfg.MODEL.V052.ENABLED)
        is_r2b = is_v052 and self.cfg.MODEL.V052.EXPERIMENT_STAGE == 'r2b'
        gt_bbox = gt_dict['search_context_anno' if is_r2b else 'search_anno'].reshape(-1, 4)
        target_visible = gt_dict.get('search_target_visible')
        if target_visible is None:
            target_visible = torch.ones(gt_bbox.shape[0], device=gt_bbox.device, dtype=torch.bool)
        else:
            target_visible = target_visible.reshape(-1).to(device=gt_bbox.device, dtype=torch.bool)
            if target_visible.numel() != gt_bbox.shape[0]:
                raise ValueError('search_target_visible does not match search annotations')
        ignore_invisible = bool(getattr(self.cfg.TRAIN, 'IGNORE_INVISIBLE_TARGET', False))
        centre_valid = (gt_dict['search_context_center_inside'].reshape(-1).bool()
                        if is_r2b else torch.ones(gt_bbox.shape[0], device=gt_bbox.device,
                                                  dtype=torch.bool))
        heat_gt = gt_bbox
        if is_r2b and not bool(centre_valid.all()):
            heat_gt = gt_bbox.clone()
            heat_gt[~centre_valid] = gt_bbox.new_tensor([.49, .49, .02, .02])
        if is_v052 and self.cfg.MODEL.V052.EXPERIMENT_STAGE == 'r1b':
            from sst_samtrack_v052.losses import positive_center_heatmap
            heat = positive_center_heatmap(heat_gt, self.cfg.DATA.SEARCH.SIZE,
                                           self.cfg.MODEL.BACKBONE.STRIDE)
        else:
            heat = generate_heatmap(heat_gt.unsqueeze(0), self.cfg.DATA.SEARCH.SIZE,
                                    self.cfg.MODEL.BACKBONE.STRIDE)[-1].unsqueeze(1)
        if is_r2b:
            heat = heat * centre_valid[:, None, None, None].to(heat.dtype)
        if ignore_invisible:
            heat = heat * target_visible[:, None, None, None].to(heat.dtype)
        pred_boxes = pred_dict["pred_boxes"]
        if not torch.isfinite(pred_boxes).all():
            raise ValueError("nonfinite predicted boxes")
        num_queries = pred_boxes.size(1)
        regression_boxes = pred_boxes
        predicted_iou = None
        if is_v052 and self.cfg.MODEL.V052.CENTER_REG_MODE == 'gt_center':
            predicted_xyxy = box_cxcywh_to_xyxy(pred_boxes).reshape(-1, 4)
            predicted_gt = box_xywh_to_xyxy(gt_bbox)[:, None].expand(-1, num_queries, -1).reshape(-1, 4).clamp(0, 1)
            _, predicted_iou = self.objective['giou'](predicted_xyxy, predicted_gt)
        if ((bool(self.cfg.MODEL.V05.ENABLED) and self.cfg.MODEL.V05.CENTER_REG_MODE == 'gt_center') or
                (bool(self.cfg.MODEL.V06.ENABLED) and self.cfg.MODEL.V06.CENTER_REG_MODE == 'gt_center') or
                (bool(self.cfg.MODEL.V061.ENABLED) and self.cfg.MODEL.V061.CENTER_REG_MODE == 'gt_center') or
                (bool(self.cfg.MODEL.V07.ENABLED) and self.cfg.MODEL.V07.CENTER_REG_MODE == 'gt_center') or
                (bool(self.cfg.MODEL.V051.ENABLED) and self.cfg.MODEL.V05.CENTER_REG_MODE == 'gt_center') or
                (is_v052 and self.cfg.MODEL.V052.CENTER_REG_MODE == 'gt_center')):
            side = pred_dict['size_map'].shape[-1]
            center = gt_bbox[:, :2] + .5 * gt_bbox[:, 2:]
            cell = (center * side).long().clamp(0, side - 1)
            index = (cell[:, 1] * side + cell[:, 0])[:, None, None].expand(-1, 2, 1)
            size = pred_dict['size_map'].flatten(2).gather(2, index).squeeze(-1)
            offset = pred_dict['offset_map'].flatten(2).gather(2, index).squeeze(-1)
            regression_boxes = torch.cat(((cell.float() + offset) / side, size), -1)[:, None]
            num_queries = 1
        pred_xyxy = box_cxcywh_to_xyxy(regression_boxes).reshape(-1, 4)
        gt_xyxy = box_xywh_to_xyxy(gt_bbox)[:, None].repeat(1, num_queries, 1).reshape(-1, 4).clamp(0, 1)
        if is_r2b or ignore_invisible:
            regression_valid = centre_valid[:, None].expand(-1, num_queries).reshape(-1)
            if ignore_invisible:
                regression_valid = regression_valid & target_visible[:, None].expand(-1, num_queries).reshape(-1)
            if bool(regression_valid.any()):
                giou, iou = self.objective['giou'](
                    pred_xyxy[regression_valid], gt_xyxy[regression_valid])
                l1 = self.objective['l1'](
                    pred_xyxy[regression_valid], gt_xyxy[regression_valid])
            else:
                giou = l1 = pred_xyxy.sum() * 0
                iou = pred_xyxy.new_zeros(1)
        else:
            giou, iou = self.objective["giou"](pred_xyxy, gt_xyxy)
            l1 = self.objective["l1"](pred_xyxy, gt_xyxy)
        location = self.objective["focal"](pred_dict["score_map"], heat)
        loss = self.loss_weight["giou"] * giou + self.loss_weight["l1"] * l1 + self.loss_weight["focal"] * location
        dense_size_offset = None
        positive_cells = 0
        if is_v052 and self.cfg.MODEL.V052.DENSE_SIZE_OFFSET_WEIGHT > 0:
            from sst_samtrack_v052.losses import positive_cell_size_offset_loss
            dense_size_offset, positive_cells = positive_cell_size_offset_loss(
                pred_dict['size_map'], pred_dict['offset_map'], gt_bbox)
            loss = loss + self.cfg.MODEL.V052.DENSE_SIZE_OFFSET_WEIGHT * dense_size_offset
        if bool(self.cfg.MODEL.V06.ENABLED) and self.cfg.MODEL.V06.STAGE in ('p2_nsra', 'p3_bssa', 'p4_cstp', 'full'):
            loss = loss + self.cfg.MODEL.V06.CG_WEIGHT * pred_dict['cg_loss']
        if bool(self.cfg.MODEL.V061.ENABLED):
            loss = loss + self.cfg.MODEL.V061.CG_WEIGHT * pred_dict['cg_loss']
        if bool(self.cfg.MODEL.V07.ENABLED):
            loss = loss + self.cfg.MODEL.V07.CG_WEIGHT * pred_dict['cg_loss']
        if bool(self.cfg.MODEL.V051.ENABLED) and self.cfg.MODEL.V051.GROUP_MODE == 'css_pair_dynamic':
            loss = loss + self.cfg.MODEL.V051.CG_WEIGHT * pred_dict['cg_loss']
        match_loss = None
        match_weight = (self.cfg.MODEL.V052.MATCH_LOSS_WEIGHT if is_v052 else
                        self.cfg.MODEL.V051.MATCH_LOSS_WEIGHT if self.cfg.MODEL.V051.ENABLED else
                        self.cfg.MODEL.V05.MATCH_LOSS_WEIGHT if self.cfg.MODEL.V05.ENABLED else 0.0)
        if match_weight:
            if 'spectral_response' not in pred_dict:
                raise ValueError('spectral match loss requires spectral response')
            logits = pred_dict['spectral_response']
            if self.cfg.MODEL.V05.ENABLED or (not is_v052 and self.cfg.MODEL.V051.MATCH_MODE == 'legacy_single') or (is_v052 and self.cfg.MODEL.V052.MATCH_MODE == 'legacy_single'):
                logits = 5.0 * logits
            positives = (heat > .5).to(logits.dtype)
            element = F.binary_cross_entropy_with_logits(logits, positives, reduction='none')
            pos_count = positives.sum().clamp_min(1)
            neg_count = (1 - positives).sum().clamp_min(1)
            match_loss = .5 * (element * positives).sum() / pos_count + .5 * (
                element * (1 - positives)).sum() / neg_count
            loss = loss + match_weight * match_loss
        if not return_status:
            return loss
        status = {"Loss/total": loss.item(), "Loss/giou": giou.item(),
                      "Loss/l1": l1.item(), "Loss/location": location.item(),
                      "IoU": iou.detach().mean().item()}
        if ignore_invisible:
            status['Count/visible_targets'] = int(target_visible.sum().item())
            status['Count/invisible_targets'] = int((~target_visible).sum().item())
        if predicted_iou is not None:
            status['IoU/predicted_center'] = predicted_iou.detach().mean().item()
            status['IoU/gt_center_conditioned'] = iou.detach().mean().item()
        if dense_size_offset is not None:
            status['Loss/positive_size_offset'] = dense_size_offset.detach().item()
            status['Count/positive_size_offset'] = positive_cells
        if bool(self.cfg.MODEL.V061.ENABLED):
            status['Loss/cg'] = pred_dict['cg_loss'].detach().item()
        if bool(self.cfg.MODEL.V07.ENABLED):
            from sst_samtrack_v07.metrics import center_diagnostics
            batch_domains = gt_dict['domain_id'].reshape(-1).long()
            if gt_bbox.shape[0] % batch_domains.numel():
                raise ValueError('v0.7 domain/slot count mismatch')
            domains = batch_domains.repeat(gt_bbox.shape[0] // batch_domains.numel())
            status.update(center_diagnostics(pred_dict, gt_bbox.detach(), domains,
                                             iou.detach().reshape(-1),
                                             self.cfg.DATA.SEARCH.SIZE))
            status['Loss/cg'] = pred_dict['cg_loss'].detach().item()
        if match_loss is not None:
            status['Loss/spectral_match'] = match_loss.item()
        return loss, status
