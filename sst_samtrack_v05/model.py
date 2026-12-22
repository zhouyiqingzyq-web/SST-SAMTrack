"""v0.5 SSTD: v0.4 encoders with optional group-level prediction decoder."""
from dataclasses import dataclass

import torch
from torch import nn

from sst_samtrack_v04.model import SSTSAMTrackV04, V04Config
from .fusion import PredictionFusion, LateGroupFusion
from .group_temporal import GroupTemporalDecoder, GroupHistory, TemplateGroupGate
from .spectral_matching import SpectralMatcher


@dataclass
class V05Config(V04Config):
    fusion_mode: str = 'weighted'
    local_refine: bool = False
    group_temporal: bool = False
    template_condition: bool = False
    query_count: int = 4
    spectral_match: bool = False
    direct_sam_fusion: bool = False
    center_reg_mode: str = 'predicted'


class SSTSAMTrackV05(SSTSAMTrackV04):
    def __init__(self, config: V05Config, cfg=None, initialize_pretrained=True):
        extended_groups = (type(self).__name__ == 'SSTSAMTrackV051' and
                           getattr(config, 'group_mode', None) == 'css_pair_dynamic' and
                           config.group_count == 3)
        if config.revision != 'implicit_slot' or (config.group_count != 2 and not extended_groups) or config.history != 3:
            raise ValueError('v0.5 requires implicit_slot, G=2 and history=3')
        if config.center_reg_mode not in ('predicted', 'gt_center'):
            raise ValueError('unsupported center regression mode')
        super().__init__(config, cfg, initialize_pretrained)
        self.prediction_fusion = PredictionFusion(config.fusion_mode, local_refine=(
            config.local_refine and not config.group_temporal))
        self.template_group_gate = TemplateGroupGate() if config.template_condition else None
        self.group_decoder = (GroupTemporalDecoder(config.query_count, config.history,
                                                   config.context_drop)
                              if config.group_temporal else None)
        self.late_fusion = LateGroupFusion() if config.group_temporal else None
        self.post_local = (PredictionFusion('weighted', local_refine=True)
                           if config.group_temporal and config.local_refine else None)
        self.spectral_matcher = SpectralMatcher() if config.spectral_match else None
        self.sam_late = (nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512))
                         if config.direct_sam_fusion else None)
        self.sam_late_eta = (nn.Parameter(torch.tensor(.01))
                             if config.direct_sam_fusion else None)

    def encode_template(self, *args, **kwargs):
        state, history = super().encode_template(*args, **kwargs)
        return state, (GroupHistory() if self.group_decoder is not None else history)

    def _decode_pack(self, pack, frame_ids=None, history=None, online=False):
        groups, spectral, condition = (pack['groups'], pack['spectral'],
                                       pack['template_condition'])
        if self.template_group_gate is not None:
            groups = self.template_group_gate(groups, spectral, condition)
        base = self.prediction_fusion(pack['fused'], groups, spectral)
        if self.group_decoder is not None:
            if online:
                decoded, tokens, _ = self.group_decoder.online(
                    groups[:, 0], spectral[:, 0], condition, history, frame_ids)
                decoded = decoded[:, None]
            else:
                decoded, tokens, _ = self.group_decoder.joint(
                    groups, spectral, condition, frame_ids)
            feature = self.late_fusion(base, groups, spectral, decoded - groups)
            if self.post_local is not None:
                feature = self.post_local(feature, groups, spectral)
        else:
            if online:
                enhanced, tokens = self.query_temporal.online(
                    base[:, 0], spectral[:, 0], history, frame_ids)
                feature = enhanced.flatten(2).transpose(1, 2)[:, None]
            else:
                feature, tokens = self.query_temporal.joint(base, spectral, frame_ids=frame_ids)
        response = None
        if self.spectral_matcher is not None:
            feature, response = self.spectral_matcher(
                feature, pack['template_spectral'], spectral)
        if self.sam_late is not None:
            feature = feature + self.sam_late_eta * self.sam_late(pack['sam_search'])
        return feature, tokens, response

    def forward(self, template, searches, template_box=None, band_mask=None, domain=None,
                frame_ids=None, wavelengths=None):
        if searches.ndim != 5 or template.ndim != 4 or frame_ids is None:
            raise ValueError('v0.5 training requires template, Search and real frame IDs')
        b, t, c, h, w = searches.shape
        state, _ = self.encode_template(template, band_mask=band_mask, domain=domain)
        pack = self._pair_features(state, searches, band_mask, domain, return_pack=True)
        feature, _, response = self._decode_pack(pack, frame_ids=frame_ids)
        grid = feature.reshape(b * t, 256, 512).transpose(1, 2).reshape(b * t, 512, 16, 16)
        output = self.head(grid)
        if response is not None:
            output['spectral_response'] = response.reshape(b * t, 1, 16, 16)
        return [{key: value.reshape(b, t, *value.shape[1:])[:, slot]
                 for key, value in output.items()} for slot in range(t)]

    def forward_step(self, search, template_state, history, band_mask, domain,
                     frame_id, wavelengths=None, crop_box_image=None):
        b = search.shape[0]
        pack = self._pair_features(template_state, search[:, None], band_mask,
                                   domain, return_pack=True)
        feature, tokens, response = self._decode_pack(pack, frame_ids=frame_id,
                                                      history=history, online=True)
        grid = feature[:, 0].transpose(1, 2).reshape(b, 512, 16, 16)
        output = self.head(grid)
        if response is not None:
            output['spectral_response'] = response[:, 0].reshape(b, 1, 16, 16)
        return output, tokens

    def append_history(self, history, context, box_crop_xyxy,
                       box_image_xyxy, frame_id, valid=None, detach=False):
        if self.group_decoder is not None:
            return self.group_decoder.append(history, context, frame_id, valid)
        return super().append_history(history, context, box_crop_xyxy,
                                      box_image_xyxy, frame_id, valid, detach)
