"""v0.5.2 model route; R0 retains the exact v0.5.1 E0 parameter graph."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from sst_samtrack_v051.model import SSTSAMTrackV051, V051Config
from .dual_view_geometry import align_local_to_context
from .dual_view_fusion import TemplateConditionedWideFusion
from .center_scale import DecoupledCenterHead


@dataclass
class V052Config(V051Config):
    experiment_stage: str = 'r0a'
    dense_size_offset_weight: float = 0.0
    context_side_fraction: float = 1.0
    center_scale_mode: str = 'legacy'


class SSTSAMTrackV052(SSTSAMTrackV051):
    def __init__(self, config: V052Config, cfg=None, initialize_pretrained=True):
        if config.experiment_stage not in ('r0a', 'r0b', 'r0c', 'r0d', 'r1a', 'r1b', 'r2a', 'r2b', 'r3a', 'r3b'):
            raise ValueError('unsupported v0.5.2 experiment stage')
        if config.experiment_stage in ('r0c', 'r0d'):
            if (config.sam_enabled or config.scfa_enabled or config.direct_sam_fusion or
                    config.sam_adapter != 'legacy_scfa' or config.group_mode != 'legacy_soft' or
                    config.decoder_mode != 'legacy'):
                raise ValueError('R0c requires the strict no-SAM2 R0a architecture')
        elif not config.sam_enabled:
            raise ValueError('SAM2 removal is isolated to R0c')
        if not 0 < config.context_side_fraction <= 1:
            raise ValueError('invalid fixed context side fraction')
        if config.dense_size_offset_weight < 0:
            raise ValueError('negative dense size/offset loss weight')
        if config.experiment_stage == 'r1a' and config.center_reg_mode != 'gt_center':
            raise ValueError('R1a requires GT-center training regression')
        if config.experiment_stage != 'r1a' and config.center_reg_mode != 'predicted':
            raise ValueError('only R1a may use GT-center training regression')
        if (config.experiment_stage == 'r1b') != (config.dense_size_offset_weight > 0):
            raise ValueError('R1b alone enables positive-cell size/offset supervision')
        if (config.experiment_stage in ('r3a', 'r3b')) != (config.match_mode == 'dense_parts'):
            raise ValueError('R3 alone enables dense spectral matching')
        if (config.experiment_stage == 'r3b') != (config.match_loss_weight > 0):
            raise ValueError('R3b alone enables the direct match supervision')
        if (config.experiment_stage == 'r0b') != (config.temporal_mode == 'recurrent'):
            raise ValueError('R0b alone enables recurrent temporal state')
        super().__init__(config, cfg, initialize_pretrained)
        if config.center_scale_mode not in ('legacy', 'decoupled'):
            raise ValueError('unsupported center/scale mode')
        if (config.experiment_stage == 'r0d') != (config.center_scale_mode == 'decoupled'):
            raise ValueError('R0d alone enables decoupled center/scale feedback')
        if config.center_scale_mode == 'decoupled':
            self.head = DecoupledCenterHead(self.head)
        self.dual_view_fusion = (TemplateConditionedWideFusion()
                                 if config.experiment_stage == 'r2b' else None)

    def _dual_view_outputs(self, pack, state, context_searches, band_mask,
                           domain, frame_ids, history, online,
                           local_extents, context_extents, local_valid,
                           context_valid, local_flipped, context_flipped):
        b, t, c, h, w = context_searches.shape
        if (self.dual_view_fusion is None or h != 256 or w != 256 or
                local_extents.shape != (b, t, 4) or
                context_extents.shape != (b, t, 4) or
                local_valid.shape != (b, t, h, w) or
                context_valid.shape != (b, t, h, w) or
                local_flipped.shape != (b, t) or
                context_flipped.shape != (b, t)):
            raise ValueError('R2b paired-view tensor contract differs')
        feature, tokens, response, _ = self._decode_pack_v051(
            pack, frame_ids=frame_ids, history=history, online=online)
        local_grid = feature.reshape(b * t, 256, 512).transpose(1, 2).reshape(
            b * t, 512, 16, 16)
        query = state.spectral.query.repeat_interleave(t, 0)
        wide_native = self.tcsa.enhanced_native(
            context_searches.reshape(b * t, c, h, w),
            band_mask.repeat_interleave(t, 0), query,
            domain.repeat_interleave(t, 0))
        template_native = state.spectral.native.repeat_interleave(t, 0)
        local_mask = F.interpolate(local_valid.reshape(b * t, 1, h, w).float(),
                                   size=(16, 16), mode='nearest') > .5
        wide_mask = F.interpolate(context_valid.reshape(b * t, 1, h, w).float(),
                                  size=(16, 16), mode='nearest') > .5
        local_extent = local_extents.reshape(b * t, 4)
        wide_extent = context_extents.reshape(b * t, 4)
        flipped_local = local_flipped.reshape(b * t).bool()
        flipped_wide = context_flipped.reshape(b * t).bool()
        grid, _ = self.dual_view_fusion(
            wide_native, template_native, local_grid, local_extent,
            wide_extent, local_valid=local_mask, wide_valid=wide_mask,
            local_flipped=flipped_local, wide_flipped=flipped_wide)
        output = self.head(grid)
        output['score_map'] = output['score_map'] * wide_mask.to(grid.dtype)
        output['pred_boxes'] = self.head.predictor.cal_bbox(
            output['score_map'], output['size_map'], output['offset_map'])
        if response is not None:
            aligned, _ = align_local_to_context(
                response.reshape(b * t, 1, 16, 16), local_extent, wide_extent,
                (16, 16), local_mask, flipped_local, flipped_wide)
            output['spectral_response'] = aligned
        return output, tokens

    def forward(self, template, searches, template_box=None, band_mask=None,
                domain=None, frame_ids=None, wavelengths=None,
                context_searches=None, local_extents=None, context_extents=None,
                local_valid=None, context_valid=None, local_flipped=None,
                context_flipped=None):
        if self.dual_view_fusion is None:
            return super().forward(template, searches, template_box, band_mask,
                                   domain, frame_ids, wavelengths)
        if context_searches is None or context_searches.shape != searches.shape:
            raise ValueError('R2b requires simultaneous local and context searches')
        b, t = searches.shape[:2]
        state, _ = self.encode_template(template, band_mask=band_mask, domain=domain)
        pack = self._pair_features(state, searches, band_mask, domain, return_pack=True)
        output, _ = self._dual_view_outputs(
            pack, state, context_searches, band_mask, domain, frame_ids,
            None, False, local_extents, context_extents, local_valid,
            context_valid, local_flipped, context_flipped)
        return [{key: value.reshape(b, t, *value.shape[1:])[:, slot]
                 for key, value in output.items()} for slot in range(t)]

    def forward_step(self, search, template_state, history, band_mask, domain,
                     frame_id, wavelengths=None, crop_box_image=None,
                     context_search=None, local_extent=None,
                     context_extent=None, local_valid=None, context_valid=None,
                     local_flipped=None, context_flipped=None):
        if self.dual_view_fusion is None:
            return super().forward_step(search, template_state, history,
                                        band_mask, domain, frame_id,
                                        wavelengths, crop_box_image)
        if context_search is None or context_search.shape != search.shape:
            raise ValueError('R2b online requires both search views')
        pack = self._pair_features(template_state, search[:, None],
                                   band_mask, domain, return_pack=True)
        return self._dual_view_outputs(
            pack, template_state, context_search[:, None], band_mask,
            domain, frame_id, history, True,
            local_extent[:, None], context_extent[:, None],
            local_valid[:, None], context_valid[:, None],
            local_flipped[:, None], context_flipped[:, None])
