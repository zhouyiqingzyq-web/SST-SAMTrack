"""Isolated v0.6.1: unified CSSTrack groups and full multi-source decoding."""
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from sst_samtrack_v04.model import SSTSAMTrackV04, V04Config, V04TemplateState
from .nsra import CSSDynamicBandSelector
from sst_samtrack_v06.bssa import BSSAStage, StagedSAM
from sst_samtrack_v06.cstp import CSTP
from sst_samtrack_v06.usstd import USSTD, DenseCenterHead
from .decoder import ProgressiveUSSTD
from .structures import FeaturePack
from .cstp import EnhancedCSTP


@dataclass
class V061Config(V04Config):
    usstd_dim: int = 256
    usstd_depth: int = 2
    usstd_heads: int = 8
    center_reg_mode: str = 'gt_center'
    cg_weight: float = 1.0
    stage: str = 'full'
    decoder_mode: str = 'progressive6'
    aggregate_stages: bool = True
    cstp_mode: str = 'original'
    cstp_spatial_depth: int = 1
    cstp_temporal_depth: int = 1


class SSTSAMTrackV061(SSTSAMTrackV04):
    def __init__(self, config: V061Config, cfg=None, initialize_pretrained=True):
        if (config.stage != 'full' or config.group_count != 3 or
                config.revision != 'implicit_slot' or config.center_reg_mode != 'gt_center'):
            raise ValueError('v0.6.1 requires the full three-group implicit-slot frontend')
        if config.decoder_mode not in ('legacy2', 'legacy6', 'uniform6', 'progressive6'):
            raise ValueError('unknown v0.6.1 decoder mode')
        expected_depth = 2 if config.decoder_mode == 'legacy2' else 6
        if (config.usstd_depth != expected_depth or config.usstd_dim != 256 or
                config.usstd_heads != 8 or config.cg_weight < 0):
            raise ValueError('v0.6.1 decoder depth/dimension/heads/CG config mismatch')
        if config.cstp_mode not in ('original', 'enhanced'):
            raise ValueError('unknown v0.6.1 CSTP mode')
        if config.cstp_spatial_depth < 1 or config.cstp_temporal_depth < 1:
            raise ValueError('CSTP stage depths must be positive')
        super().__init__(config, cfg, initialize_pretrained)
        del self.query_temporal
        del self.head
        del self.group_fusion
        if config.decoder_mode.startswith('legacy'):
            depth = 2 if config.decoder_mode == 'legacy2' else 6
            self.usstd = USSTD(config.group_count, config.usstd_dim,
                               depth, config.usstd_heads, use_band_identity=True)
        else:
            self.usstd = ProgressiveUSSTD(config.usstd_dim, config.usstd_heads,
                                          mode='uniform' if config.decoder_mode == 'uniform6' else 'progressive',
                                          aggregate=config.aggregate_stages)
        if config.stage not in ('p4_cstp', 'full'):
            for parameter in self.usstd.temporal.parameters():
                parameter.requires_grad_(False)
        self.head = DenseCenterHead(config.usstd_dim)
        if config.stage in ('p4_cstp', 'full'):
            self.cstp = CSTP(c_max=config.c_max)
            if config.cstp_mode == 'enhanced':
                if config.decoder_mode.startswith('legacy'):
                    raise ValueError('enhanced CSTP requires full multi-source alignment')
                self.cstp = EnhancedCSTP(spatial_depth=config.cstp_spatial_depth,
                                          temporal_depth=config.cstp_temporal_depth)
        if config.stage in ('p2_nsra', 'p3_bssa', 'p4_cstp', 'full'):
            self.nsra = CSSDynamicBandSelector(config.c_max)
            if config.stage == 'p2_nsra':
                self.sam_context_map = torch.nn.Linear(config.spectral_dim, 256)
            else:
                self.bssa_stages = torch.nn.ModuleList((
                    BSSAStage(192, use_band_identity=config.stage == 'full'),
                    BSSAStage(384, use_band_identity=config.stage == 'full')))
                self.sam_stager = StagedSAM(self.sam_prior)
                del self.prompts
                del self.sam_injection
                if self.scfa is not None:
                    del self.scfa
            # Dynamic real-band groups replace the old soft projection parameters.
            for name in ('group_queries', 'sam_queries', 'group_center_logits',
                         'sam_center_logits', 'center_shift', 'band_embed'):
                if hasattr(self.tcsa, name):
                    delattr(self.tcsa, name)

    def encode_template(self, *args, **kwargs):
        if self.config.stage in ('p2_nsra', 'p3_bssa', 'p4_cstp', 'full'):
            template = args[0]
            mask, domain = kwargs['band_mask'], kwargs['domain']
            if template.ndim != 4 or mask.shape != template.shape[:2]:
                raise ValueError('P2 template/mask contract mismatch')
            windows, valid = self.tcsa.enhanced_native.encode_windows(template, mask)
            query, _ = self.tcsa.implicit_condition(windows, valid)
            native = self.tcsa.enhanced_native.aggregate_windows(windows, valid, query, domain)
            spectral = SimpleNamespace(native=native, query=query, band_valid=mask.clone())
            state = V04TemplateState(None, None, spectral, None, None, domain.clone())
            state.raw_template = template
            history = self.cstp.init_state(native) if self.config.stage in ('p4_cstp', 'full') else None
            return state, history
        state, _ = super().encode_template(*args, **kwargs)
        return state, None

    def _pair_features(self, state, searches, band_mask, domain, return_pack=False):
        if self.config.stage == 'p1_usstd':
            return super()._pair_features(state, searches, band_mask, domain, return_pack)
        if not return_pack:
            raise ValueError('P2 exposes only the multi-source pack')
        b, t, c, h, w = searches.shape
        if (t < 1 or c != self.config.c_max or band_mask.shape != (b, c) or
                not torch.equal(domain, state.domain)):
            raise ValueError('P2 search/mask/domain contract mismatch')
        bt, g, nz, nx = b*t, 3, 64, 256
        z = state.raw_template.repeat_interleave(t, 0)
        x = searches.reshape(bt, c, h, w)
        mask = band_mask.repeat_interleave(t, 0)
        domains = domain.repeat_interleave(t, 0)
        selection = self.nsra(z, x, mask, domains)
        z_groups = self._hivit_input(selection.hivit_template).reshape(bt*g, 3, 128, 128)
        x_groups = self._hivit_input(selection.hivit_search).reshape(bt*g, 3, h, w)
        z_stems = self.hivit.encode_template_stem(z_groups)
        visual = self.hivit.prepare_joint(x_groups, z_stems)
        query = state.spectral.query.repeat_interleave(t, 0)
        native_z = state.spectral.native.repeat_interleave(t, 0)
        native_x = self.tcsa.enhanced_native(x, mask, query, domains)
        low = torch.cat((native_z, native_x), 1)
        vit = self.spectral_vit.prepare(native_z, native_x)
        if self.config.stage in ('p3_bssa', 'p4_cstp', 'full'):
            z_sam, z_outputs = self.sam_stager.prepare(selection.sam_template)
            x_sam, x_outputs = self.sam_stager.prepare(selection.sam_search)
        elif self.scfa is None:
            prior_z = self.sam_prior(selection.sam_template)
            prior_x = self.sam_prior(selection.sam_search)
        else:
            prior_z, grid_z = self.sam_prior(selection.sam_template, return_grid=True)
            prior_x, grid_x = self.sam_prior(selection.sam_search, return_grid=True)
            if tuple(grid_z) != (8, 8) or tuple(grid_x) != (16, 16):
                raise ValueError('P2 SAM spatial grid mismatch')
        if self.config.stage not in ('p3_bssa', 'p4_cstp', 'full'):
            prior = torch.cat((prior_z, prior_x), 1)
        h_context = torch.cat((selection.hivit_context_z, selection.hivit_context_x), 1)
        a_context = torch.cat((selection.sam_context_z, selection.sam_context_x), 1)
        starts, ends, vit_ends = (0, 5), (5, 12), (2, 4)
        for stage in range(2):
            visual = self.hivit.run_range(visual, starts[stage], ends[stage])
            vit = self.spectral_vit.run_range(vit, 0 if stage == 0 else vit_ends[0], vit_ends[stage])
            grouped = visual.reshape(bt, g, nz+nx, 512)
            if self.config.stage in ('p3_bssa', 'p4_cstp', 'full'):
                sam_start, sam_end = ((0, 3), (3, 10))[stage]
                z_sam, z_outputs = self.sam_stager.run(z_sam, z_outputs, sam_start, sam_end)
                x_sam, x_outputs = self.sam_stager.run(x_sam, x_outputs, sam_start, sam_end)
                z_length = z_sam.shape[1] * z_sam.shape[2]
                z_shape, x_shape = z_sam.shape, x_sam.shape
                sam_joint = torch.cat((z_sam.flatten(1, 2), x_sam.flatten(1, 2)), 1)
                grouped, vit, sam_joint = self.bssa_stages[stage](
                    grouped, vit, sam_joint, h_context, a_context,
                    selection.hivit_indices if self.config.stage == 'full' else None,
                    selection.sam_indices if self.config.stage == 'full' else None)
                z_sam = sam_joint[:, :z_length].reshape(z_shape)
                x_sam = sam_joint[:, z_length:].reshape(x_shape)
                z_sam, z_outputs = self.sam_stager.replace_last(z_sam, z_outputs)
                x_sam, x_outputs = self.sam_stager.replace_last(x_sam, x_outputs)
            else:
                shared = low + self.deep_scale * self.vit_to_native(vit) + h_context
                grouped, vit = self.prompts[stage](grouped, shared, vit)
            if stage == 1 and self.config.stage not in ('p3_bssa', 'p4_cstp', 'full'):
                spectral_final = low + self.deep_scale * self.vit_to_native(self.spectral_vit.finish(vit))
                spectral_final = spectral_final + h_context
                active_prior = prior + self.sam_context_map(a_context)
                if self.scfa is not None:
                    active_prior = torch.cat((self.scfa(spectral_final[:, :nz], active_prior[:, :nz]),
                                              self.scfa(spectral_final[:, nz:], active_prior[:, nz:])), 1)
                expanded = active_prior[:, None].expand(bt, g, nz+nx, 256)
                grouped = self.sam_injection(grouped.reshape(bt*g, nz+nx, 512),
                                             expanded.reshape(bt*g, nz+nx, 256)).reshape(bt, g, nz+nx, 512)
            visual = grouped.reshape(bt*g, nz+nx, 512)
        if self.config.stage in ('p3_bssa', 'p4_cstp', 'full'):
            z_sam, z_outputs = self.sam_stager.run(z_sam, z_outputs, 10, 12)
            x_sam, x_outputs = self.sam_stager.run(x_sam, x_outputs, 10, 12)
            active_prior = torch.cat((self.sam_stager.finish(z_outputs),
                                      self.sam_stager.finish(x_outputs)), 1)
            spectral_final = low + self.deep_scale * self.vit_to_native(self.spectral_vit.finish(vit)) + h_context
        visual = self.hivit.finish(self.hivit.run_range(visual, 12, 20))
        joint_visual = visual.reshape(b, t, g, nz+nx, 512)
        visual_template, visual_search = joint_visual[:, :, :, :nz], joint_visual[:, :, :, nz:]
        spectral_joint = spectral_final.reshape(b, t, nz+nx, 128)
        sam_joint = active_prior.reshape(b, t, nz+nx, 256)
        return dict(groups=visual_search, hivit_template=visual_template,
                    native_search=native_x.reshape(b, t, nx, 128),
                    spectral=spectral_joint[:, :, nz:], vipt_template=spectral_joint[:, :, :nz],
                    sam_search=sam_joint[:, :, nz:], sam_template=sam_joint[:, :, :nz],
                    cg_loss=selection.cg_loss, hivit_indices=selection.hivit_indices,
                    sam_indices=selection.sam_indices)

    def _feature_pack(self, pack, identity):
        groups, native, vipt, sam = (pack['groups'], pack['native_search'],
                                     pack['spectral'], pack['sam_search'])
        b, t = groups.shape[:2]
        stable = identity[:, None].expand(b, t, 64, 128).reshape(b*t, 64, 128)
        return FeaturePack(
            groups.reshape(b*t, 3, 256, 512), native.reshape(b*t, 256, 128),
            vipt.reshape(b*t, 256, 128), sam.reshape(b*t, 256, 256), stable,
            pack['hivit_template'].reshape(b*t, 3, 64, 512),
            pack['vipt_template'].reshape(b*t, 64, 128),
            pack['sam_template'].reshape(b*t, 64, 256),
            pack['hivit_indices'].reshape(b*t, 3, 3),
            pack['sam_indices'].reshape(b*t, 3)).validate()

    def _step_cstp(self, pack, identity, history):
        if self.config.cstp_mode == 'original':
            return self.cstp.step(pack['groups'][:, 0], pack['spectral'][:, 0],
                                  pack['sam_search'][:, 0], identity,
                                  pack['hivit_indices'].reshape(-1, 3, 3), history)
        features = self._feature_pack(pack, identity)
        aligned = self.usstd.align(features, history)
        return self.cstp.step(aligned, history)

    def _decode(self, pack, identity, temporal=None):
        groups, native, vipt, sam = (pack['groups'], pack['native_search'],
                                     pack['spectral'], pack['sam_search'])
        b, t = groups.shape[:2]
        stable = identity[:, None].expand(b, t, 64, 128).reshape(b*t, 64, 128)
        current = None if temporal is None else temporal.reshape(b*t, 12, 256)
        if self.config.decoder_mode.startswith('legacy'):
            flat = self.usstd(groups.reshape(b*t, 3, 256, 512),
                              native.reshape(b*t, 256, 128),
                              vipt.reshape(b*t, 256, 128),
                              sam.reshape(b*t, 256, 256), stable, current,
                              pack['hivit_indices'].reshape(b*t, 3, 3))
        else:
            features = self._feature_pack(pack, identity)
            flat = self.usstd(features, current)
        return self.head(flat)

    def forward(self, template, searches, template_box=None, band_mask=None,
                domain=None, frame_ids=None, wavelengths=None):
        if searches.ndim != 5 or searches.shape[1] != 3:
            raise ValueError('P1 training requires exactly three Search slots')
        if frame_ids is None or frame_ids.shape != searches.shape[:2]:
            raise ValueError('P1 requires search frame IDs [B,3]')
        b, t = searches.shape[:2]
        state, history = self.encode_template(template, band_mask=band_mask, domain=domain)
        pack = self._pair_features(state, searches, band_mask, domain, return_pack=True)
        if self.config.stage in ('p4_cstp', 'full'):
            indices = pack['hivit_indices'].reshape(b, t, 3, 3)
            outputs = []
            for slot in range(t):
                single = {key: value[:, slot:slot+1] for key, value in pack.items()
                          if key in ('groups', 'native_search', 'spectral', 'sam_search',
                                     'hivit_template', 'vipt_template', 'sam_template')}
                if self.config.stage == 'full':
                    single['hivit_indices'] = indices[:, slot:slot+1]
                    single['sam_indices'] = pack['sam_indices'].reshape(b, t, 3)[:, slot:slot+1]
                history = self._step_cstp(single, state.spectral.native, history)
                outputs.append(self._decode(single, state.spectral.native, history))
            parts = outputs
        else:
            output = self._decode(pack, state.spectral.native)
            parts = [{key: value.reshape(b, t, *value.shape[1:])[:, slot]
                      for key, value in output.items()} for slot in range(t)]
        if self.config.stage in ('p2_nsra', 'p3_bssa', 'p4_cstp', 'full'):
            for part in parts:
                part['cg_loss'] = pack['cg_loss']
        return parts

    def forward_step(self, search, template_state, history, band_mask, domain,
                     frame_id, wavelengths=None, crop_box_image=None):
        pack = self._pair_features(template_state, search[:, None], band_mask,
                                   domain, return_pack=True)
        if self.config.stage in ('p4_cstp', 'full'):
            context = self._step_cstp(pack, template_state.spectral.native, history)
            return self._decode(pack, template_state.spectral.native, context), context
        return self._decode(pack, template_state.spectral.native), None

    def append_history(self, history, context, box_crop_xyxy, box_image_xyxy,
                       frame_id, valid=None, detach=False):
        return context.detach() if self.config.stage in ('p4_cstp', 'full') else None
