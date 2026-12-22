"""v0.5.1 selectable experiments; v0.5 modules remain the sole base model."""
from dataclasses import dataclass

import torch

from sst_samtrack_v05.model import SSTSAMTrackV05, V05Config
from sst_samtrack_v05.group_temporal import GroupHistory
from .temporal_state import RecurrentGroupTemporalDecoder
from .spectral_matching import DensePartSpectralMatcher
from .spectral_sam_adapter import SpectralContentSAMAdapter
from .usstd import LightweightUSSTD
from .band_selection import PairBandSelector
from .fusion import TemplateGroupGateG, LateGroupFusionG
from .interaction import CrossStageBSSI


@dataclass
class V051Config(V05Config):
    group_mode: str = 'legacy_soft'
    cg_weight: float = 0.0
    temporal_mode: str = 'legacy_history'
    cross_group_temporal: bool = False
    relative_slot_embed: bool = False
    match_mode: str = 'legacy_single'
    template_part_queries: int = 4
    match_loss_weight: float = 0.0
    sam_adapter: str = 'legacy_scfa'
    bssi_mode: str = 'legacy'
    decoder_mode: str = 'legacy'
    usstd_dim: int = 256
    usstd_heads: int = 8


class SSTSAMTrackV051(SSTSAMTrackV05):
    """E0 has exactly the v0.5 parameter graph; E1 replaces only its decoder."""

    def __init__(self, config: V051Config, cfg=None, initialize_pretrained=True):
        if config.temporal_mode not in ('legacy_history', 'recurrent'):
            raise ValueError('unsupported v0.5.1 temporal mode')
        if config.group_mode not in ('legacy_soft', 'css_pair_dynamic') or config.cg_weight < 0:
            raise ValueError('unsupported v0.5.1 group mode or CG weight')
        if config.group_mode == 'css_pair_dynamic' and (
                config.temporal_mode != 'recurrent' or not config.cross_group_temporal):
            raise ValueError('dynamic groups require cross-group recurrent state')
        if config.group_count == 3 and config.fusion_mode != 'weighted':
            raise ValueError('three-group experiment uses inherited weighted base fusion')
        if config.temporal_mode == 'recurrent' and not config.group_temporal:
            raise ValueError('recurrent mode requires v0.5 group temporal path')
        if config.temporal_mode == 'legacy_history' and (
                config.cross_group_temporal or config.relative_slot_embed):
            raise ValueError('recurrent switches cannot be enabled in legacy mode')
        if config.match_mode not in ('legacy_single', 'dense_parts'):
            raise ValueError('unsupported v0.5.1 matching mode')
        if config.match_mode == 'dense_parts' and not config.spectral_match:
            raise ValueError('dense matching requires spectral match enabled')
        if config.match_loss_weight < 0 or (config.match_loss_weight and not config.spectral_match):
            raise ValueError('invalid spectral match loss configuration')
        if config.sam_adapter not in ('legacy_scfa', 'spectral_content', 'bidirectional'):
            raise ValueError('unsupported SAM adapter mode')
        if config.bssi_mode not in ('legacy', 'cross'):
            raise ValueError('unsupported BSSI mode')
        if config.decoder_mode not in ('legacy', 'light2', 'light3'):
            raise ValueError('unsupported USSTD decoder mode')
        if config.decoder_mode == 'light3' and config.temporal_mode != 'recurrent':
            raise ValueError('third USSTD layer requires recurrent state')
        if config.decoder_mode == 'light3' and config.query_count != 4:
            raise ValueError('third USSTD layer currently requires four queries per group')
        super().__init__(config, cfg, initialize_pretrained)
        if config.temporal_mode == 'recurrent':
            self.group_decoder = RecurrentGroupTemporalDecoder(
                groups=config.group_count, queries=config.query_count,
                history=config.history, context_drop=config.context_drop,
                cross_group=config.cross_group_temporal,
                relative_slot=config.relative_slot_embed,
                band_identity=config.group_mode == 'css_pair_dynamic')
        if config.group_count == 3:
            if self.template_group_gate is not None:
                self.template_group_gate = TemplateGroupGateG(3)
            self.late_fusion = LateGroupFusionG(3)
        if config.match_mode == 'dense_parts':
            self.spectral_matcher = DensePartSpectralMatcher(
                parts=config.template_part_queries)
        self.sam_content = (SpectralContentSAMAdapter(
            bidirectional=config.sam_adapter == 'bidirectional')
            if config.sam_adapter != 'legacy_scfa' else None)
        self.usstd = (LightweightUSSTD(dim=config.usstd_dim,
                                      heads=config.usstd_heads,
                                      layers=2 if config.decoder_mode == 'light2' else 3,
                                      groups=config.group_count)
                      if config.decoder_mode != 'legacy' else None)
        self.pair_selector = (PairBandSelector(groups=config.group_count, c_max=config.c_max)
                              if config.group_mode == 'css_pair_dynamic' else None)
        if config.bssi_mode == 'cross':
            self.prompts = torch.nn.ModuleList(CrossStageBSSI(config.group_count)
                                               for _ in range(2))

    def encode_template(self, template, *args, **kwargs):
        state, history = super().encode_template(template, *args, **kwargs)
        if self.pair_selector is not None:
            state.raw_template = template
        return state, history

    def _dynamic_pair_inputs(self, state, searches, band_mask, domain, repeated):
        if self.pair_selector is None:
            return None
        b, t, c, h, w = searches.shape
        g = self.config.group_count
        template = state.raw_template[:, None].expand(b, t, c, *state.raw_template.shape[-2:])
        template = template.reshape(b * t, c, *state.raw_template.shape[-2:])
        search = searches.reshape(b * t, c, h, w)
        mask = band_mask.repeat_interleave(t, 0)
        indices, context, cg_loss = self.pair_selector(template, search, mask)
        selected_z, selected_x = self.pair_selector.gather_pair(template, search, indices)
        z_groups = self._hivit_input(selected_z[:, :g])
        stems = self.hivit.encode_template_stem(
            z_groups.reshape(b * t * g, 3, *selected_z.shape[-2:]))
        template_prior = self.sam_prior(selected_z[:, g])
        search_native = self.tcsa.enhanced_native(
            search, mask, repeated.query, domain.repeat_interleave(t, 0))
        search_native = search_native + context[:, None]
        return (selected_x[:, :g], search_native, selected_x[:, g], stems,
                template_prior, cg_loss, indices.reshape(b, t, g + 1, 3))

    def _adapt_final_prior(self, spectral_final, active_prior, nz):
        if getattr(self, 'sam_content', None) is None:
            return spectral_final, active_prior
        if spectral_final is None:
            raise ValueError('spectral content SAM adapter requires final spectral tokens')
        spec_z, sam_z = self.sam_content(spectral_final[:, :nz], active_prior[:, :nz])
        spec_x, sam_x = self.sam_content(spectral_final[:, nz:], active_prior[:, nz:])
        return torch.cat((spec_z, spec_x), 1), torch.cat((sam_z, sam_x), 1)

    def _decode_pack_v051(self, pack, frame_ids=None, history=None, online=False):
        if self.config.temporal_mode == 'legacy_history':
            feature, tokens, response = super()._decode_pack(
                pack, frame_ids=frame_ids, history=history, online=online)
            if self.usstd is not None:
                feature = self.usstd(pack, feature)
            return feature, tokens, response, None
        groups, spectral, condition = (pack['groups'], pack['spectral'],
                                       pack['template_condition'])
        if self.template_group_gate is not None:
            groups = self.template_group_gate(groups, spectral, condition)
        base = (pack['fused'] if self.config.group_count == 3 else
                self.prediction_fusion(pack['fused'], groups, spectral))
        if online:
            decoded, tokens, _ = self.group_decoder.online(
                groups[:, 0], spectral[:, 0], condition,
                pack['template_spectral'][:, 0], history, frame_ids,
                band_ids=(pack['band_ids'][:, 0, :self.config.group_count]
                          if pack['band_ids'] is not None else None))
            decoded = decoded[:, None]
            states = (tokens[0][:, None], tokens[1][:, None])
        else:
            decoded, states, _ = self.group_decoder.joint(
                groups, spectral, condition, pack['template_spectral'], frame_ids,
                band_ids=(pack['band_ids'][:, :, :self.config.group_count]
                          if pack['band_ids'] is not None else None))
            tokens = states
        feature = self.late_fusion(base, groups, spectral, decoded - groups)
        if self.post_local is not None:
            feature = self.post_local(feature, groups, spectral)
        response = None
        if self.spectral_matcher is not None:
            feature, response = self.spectral_matcher(
                feature, pack['template_spectral'], spectral)
        if self.sam_late is not None:
            feature = feature + self.sam_late_eta * self.sam_late(pack['sam_search'])
        if self.usstd is not None:
            feature = self.usstd(pack, feature, states)
        return feature, tokens, response, states

    def forward(self, template, searches, template_box=None, band_mask=None, domain=None,
                frame_ids=None, wavelengths=None):
        if searches.ndim != 5 or template.ndim != 4 or frame_ids is None:
            raise ValueError('v0.5.1 requires template, searches and real frame IDs')
        b, t, _, _, _ = searches.shape
        state, _ = self.encode_template(template, band_mask=band_mask, domain=domain)
        pack = self._pair_features(state, searches, band_mask, domain, return_pack=True)
        feature, _, response, _ = self._decode_pack_v051(pack, frame_ids=frame_ids)
        grid = feature.reshape(b * t, 256, 512).transpose(1, 2).reshape(b * t, 512, 16, 16)
        output = self.head(grid)
        if response is not None:
            output['spectral_response'] = response.reshape(b * t, 1, 16, 16)
        result = [{key: value.reshape(b, t, *value.shape[1:])[:, slot]
                   for key, value in output.items()} for slot in range(t)]
        if pack['cg_loss'] is not None:
            result[0]['cg_loss'] = pack['cg_loss']
        return result

    def forward_step(self, search, template_state, history, band_mask, domain,
                     frame_id, wavelengths=None, crop_box_image=None):
        b = search.shape[0]
        pack = self._pair_features(template_state, search[:, None], band_mask,
                                   domain, return_pack=True)
        feature, tokens, response, _ = self._decode_pack_v051(
            pack, frame_ids=frame_id, history=history, online=True)
        grid = feature[:, 0].transpose(1, 2).reshape(b, 512, 16, 16)
        output = self.head(grid)
        if response is not None:
            output['spectral_response'] = response[:, 0].reshape(b, 1, 16, 16)
        return output, tokens

    def append_history(self, history, context, box_crop_xyxy,
                       box_image_xyxy, frame_id, valid=None, detach=False):
        if self.config.temporal_mode == 'recurrent':
            return self.group_decoder.append(history, context, frame_id, valid,
                                             detach=detach)
        return super().append_history(history, context, box_crop_xyxy,
                                      box_image_xyxy, frame_id, valid, detach)
