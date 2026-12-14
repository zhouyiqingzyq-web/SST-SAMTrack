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
        is_v06 = bool(self.cfg.MODEL.V06.ENABLED)
        is_v061 = bool(self.cfg.MODEL.V061.ENABLED)
        is_v04 = bool(self.cfg.MODEL.V04.ENABLED) or is_v05 or is_v06 or is_v061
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
            output = self.net(template, searches, band_mask=band_mask,
                              domain=domain, frame_ids=ids)
        else:
            z_xywh = data["template_anno"][0]
            z_xyxy = box_xywh_to_xyxy(z_xywh)
            output = self.net(template, searches, z_xyxy, band_mask, domain, frame_ids=ids)
        pred_boxes = torch.cat([part["pred_boxes"].reshape(batch, -1, 4) for part in output], 0)
        result = {"pred_boxes": pred_boxes,
                  "score_map": torch.cat([part["score_map"] for part in output], 0)}
        if is_v05 or is_v06 or is_v061:
            result['size_map'] = torch.cat([part['size_map'] for part in output], 0)
            result['offset_map'] = torch.cat([part['offset_map'] for part in output], 0)
            if is_v05 and self.cfg.MODEL.V05.SPECTRAL_MATCH:
                result['spectral_response'] = torch.cat([part['spectral_response'] for part in output], 0)
            if is_v06 and self.cfg.MODEL.V06.STAGE in ('p2_nsra', 'p3_bssa', 'p4_cstp', 'full'):
                result['cg_loss'] = output[0]['cg_loss']
            if is_v061:
                result['cg_loss'] = output[0]['cg_loss']
        return result

    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        gt_bbox = gt_dict["search_anno"].reshape(-1, 4)
        heat = generate_heatmap(gt_bbox.unsqueeze(0), self.cfg.DATA.SEARCH.SIZE,
                                self.cfg.MODEL.BACKBONE.STRIDE)[-1].unsqueeze(1)
        pred_boxes = pred_dict["pred_boxes"]
        if not torch.isfinite(pred_boxes).all():
            raise ValueError("nonfinite predicted boxes")
        num_queries = pred_boxes.size(1)
        regression_boxes = pred_boxes
        if ((bool(self.cfg.MODEL.V05.ENABLED) and self.cfg.MODEL.V05.CENTER_REG_MODE == 'gt_center') or
                (bool(self.cfg.MODEL.V06.ENABLED) and self.cfg.MODEL.V06.CENTER_REG_MODE == 'gt_center') or
                (bool(self.cfg.MODEL.V061.ENABLED) and self.cfg.MODEL.V061.CENTER_REG_MODE == 'gt_center')):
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
        giou, iou = self.objective["giou"](pred_xyxy, gt_xyxy)
        l1 = self.objective["l1"](pred_xyxy, gt_xyxy)
        location = self.objective["focal"](pred_dict["score_map"], heat)
        loss = self.loss_weight["giou"] * giou + self.loss_weight["l1"] * l1 + self.loss_weight["focal"] * location
        if bool(self.cfg.MODEL.V06.ENABLED) and self.cfg.MODEL.V06.STAGE in ('p2_nsra', 'p3_bssa', 'p4_cstp', 'full'):
            loss = loss + self.cfg.MODEL.V06.CG_WEIGHT * pred_dict['cg_loss']
        if bool(self.cfg.MODEL.V061.ENABLED):
            loss = loss + self.cfg.MODEL.V061.CG_WEIGHT * pred_dict['cg_loss']
        match_loss = None
        if bool(self.cfg.MODEL.V05.ENABLED) and self.cfg.MODEL.V05.MATCH_LOSS_WEIGHT:
            if 'spectral_response' not in pred_dict:
                raise ValueError('spectral match loss requires spectral response')
            logits = 5.0 * pred_dict['spectral_response']
            positives = (heat > .5).to(logits.dtype)
            element = F.binary_cross_entropy_with_logits(logits, positives, reduction='none')
            pos_count = positives.sum().clamp_min(1)
            neg_count = (1 - positives).sum().clamp_min(1)
            match_loss = .5 * (element * positives).sum() / pos_count + .5 * (
                element * (1 - positives)).sum() / neg_count
            loss = loss + self.cfg.MODEL.V05.MATCH_LOSS_WEIGHT * match_loss
        if not return_status:
            return loss
        status = {"Loss/total": loss.item(), "Loss/giou": giou.item(),
                      "Loss/l1": l1.item(), "Loss/location": location.item(),
                      "IoU": iou.detach().mean().item()}
        if bool(self.cfg.MODEL.V061.ENABLED):
            status['Loss/cg'] = pred_dict['cg_loss'].detach().item()
        if match_loss is not None:
            status['Loss/spectral_match'] = match_loss.item()
        return loss, status
