"""v0.4 shared HiViT/ViPT/SAM tracker with synchronized spectral prompts."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from lib.config.csstrack.config import cfg as baseline_cfg
from sst_samtrack.head import CenterHead
from sst_samtrack_v03.query_temporal import QueryTemporal, HistoryState
from .hivit_stage import StagedTrackingHiViT
from .spectral import TCSAV04, ImplicitTCSAV04
from .implicit_temporal import ImplicitQueryTemporal, TemporalHistory
from .spectral_vit import SpectralViTEncoder
from .interaction import StageBSSI, NonlinearGroupFusion
from .spectral_sam_adapter import SpectralConditionedFoundationAdapter


@dataclass
class V04Config:
    c_max: int = 25
    group_count: int = 2
    spectral_dim: int = 128
    window_attn_depth: int = 1
    target_aggregation: bool = True
    domain_adapter: bool = True
    vit_depth: int = 4
    frozen_vit: bool = True
    frozen_hivit: bool = True
    prompt_blocks: tuple = (5, 12)
    reverse_prompt: bool = True
    sam2_root: str | None = None
    sam_variant: str = "tiny"
    sam_checkpoint: str | None = None
    context_drop: float = .1
    history: int = 4
    hivit_input_norm: bool = True
    revision: str = "legacy"
    scfa_enabled: bool = False
    scfa_type: str = "spectral_query"
    scfa_inner_dim: int = 64
    scfa_init_scale: float = .01
    sam_enabled: bool = True


@dataclass
class V04TemplateState:
    groups: torch.Tensor
    stems: torch.Tensor
    spectral: object
    sam_prior: torch.Tensor | None
    box: torch.Tensor | None
    domain: torch.Tensor


class SSTSAMTrackV04(nn.Module):
    def _dynamic_pair_inputs(self, state, searches, band_mask, domain, repeated):
        """Versioned pair-selection hook; static v0.4/v0.5 returns no override."""
        return None

    def _adapt_final_prior(self, spectral_final, active_prior, nz):
        """Optional versioned hook; v0.4/v0.5 paths remain exact identity."""
        return spectral_final, active_prior

    def __init__(self, config: V04Config, cfg=None, initialize_pretrained=True):
        super().__init__()
        self.config = config
        if config.revision not in ("legacy", "implicit_slot"):
            raise ValueError("unknown v0.4 TCSA/SCTM revision")
        if config.scfa_type != "spectral_query":
            raise ValueError("only audited spectral_query SCFA is supported")
        if not config.sam_enabled and config.scfa_enabled:
            raise ValueError("SCFA requires SAM2")
        cfg = cfg or baseline_cfg
        if (config.c_max != 25 or config.spectral_dim != 128 or
                config.prompt_blocks != (5, 12) or config.group_count < 1 or
                cfg.MODEL.BACKBONE.CAT_MODE != "direct" or
                cfg.MODEL.BACKBONE.STRIDE != 16):
            raise ValueError("v0.4 audited 25-band/direct/stride16/5,12 contract required")
        tcsa_class = ImplicitTCSAV04 if config.revision == "implicit_slot" else TCSAV04
        self.tcsa = tcsa_class(config.c_max, config.group_count, config.spectral_dim,
                               config.window_attn_depth, config.target_aggregation,
                               config.domain_adapter, use_sam=config.sam_enabled)
        self.hivit = StagedTrackingHiViT(cfg)
        if self.hivit.backbone.num_main_blocks != 20:
            raise ValueError("v0.4 stage schedule requires 20 HiViT main blocks")
        self.spectral_vit = SpectralViTEncoder(config.spectral_dim, config.vit_depth,
                                                config.frozen_vit)
        self.vit_to_native = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, config.spectral_dim))
        self.deep_scale = nn.Parameter(torch.tensor(.01))
        self.prompts = nn.ModuleList(StageBSSI(reverse=config.reverse_prompt) for _ in range(2))
        self.group_fusion = NonlinearGroupFusion(spectral_dim=config.spectral_dim)
        if config.sam_enabled:
            from sst_samtrack_v03.sam_prior import SAMSpatialPrior, SAMTrackingInjection
            if not config.sam2_root:
                raise ValueError("SAM2 source root required for v0.4")
            self.sam_prior = SAMSpatialPrior(config.sam2_root, config.sam_variant,
                                             config.sam_checkpoint if initialize_pretrained else None)
            self.sam_injection = SAMTrackingInjection()
        else:
            self.sam_prior = None
            self.sam_injection = None
        self.scfa = (SpectralConditionedFoundationAdapter(
            spectral_dim=config.spectral_dim, inner_dim=config.scfa_inner_dim,
            init_scale=config.scfa_init_scale) if config.scfa_enabled else None)
        if config.revision == "implicit_slot":
            self.query_temporal = ImplicitQueryTemporal(config.spectral_dim,
                                                        config.context_drop, config.history)
        else:
            self.query_temporal = QueryTemporal(config.spectral_dim, config.context_drop,
                                                 config.history)
        self.head = CenterHead(dim=512, hidden=cfg.MODEL.HEAD.NUM_CHANNELS,
                               feat_sz=cfg.DATA.SEARCH.SIZE // 16)
        if config.frozen_hivit:
            for parameter in self.hivit.parameters():
                parameter.requires_grad_(False)
            self.hivit.eval()

    def _hivit_input(self, groups):
        if not self.config.hivit_input_norm:
            return groups
        shape = (1,) * (groups.ndim - 3) + (3, 1, 1)
        mean = groups.new_tensor((.485, .456, .406)).view(shape)
        std = groups.new_tensor((.229, .224, .225)).view(shape)
        return (groups - mean) / std

    def encode_template(self, template, template_box=None, band_mask=None, domain=None,
                        wavelengths=None, crop_box_image=None):
        b = template.shape[0]
        if domain is None or domain.shape != (b,):
            raise ValueError("v0.4 requires per-sample domain metadata")
        if band_mask is None:
            raise ValueError("v0.4 requires a valid-band mask")
        spectral = (self.tcsa.encode_template(template, band_mask, domain)
                    if self.config.revision == "implicit_slot" else
                    self.tcsa.encode_template(template, template_box, band_mask, domain))
        groups = self._hivit_input(spectral.groups)
        _, g, _, h, w = groups.shape
        stems = self.hivit.encode_template_stem(groups.reshape(b * g, 3, h, w))
        stems = stems.reshape(b, g, stems.shape[1], stems.shape[2])
        if not self.config.sam_enabled:
            prior = None
        elif self.scfa is None:
            prior = self.sam_prior(spectral.sam_image)
        else:
            prior, grid = self.sam_prior(spectral.sam_image, return_grid=True)
            expected = spectral.sam_image.shape[-2] // 16, spectral.sam_image.shape[-1] // 16
            if tuple(grid) != expected or spectral.native.shape[1] != expected[0] * expected[1]:
                raise ValueError("template SAM FPN and native spectral grid differ")
        if self.config.revision == "implicit_slot":
            history = TemporalHistory()
            template_box = None
        else:
            anchor = self.query_temporal.make_anchor(stems[:, 0], spectral.native,
                                                      template_box, spectral.query)
            history = HistoryState(anchor)
        state = V04TemplateState(groups, stems, spectral, prior, template_box, domain.clone())
        return state, history

    def _pair_features(self, state, searches, band_mask, domain, return_pack=False):
        b, t, c, h, w = searches.shape
        g = self.config.group_count
        if (state.groups.shape[0] != b or band_mask.shape != (b, c) or
                not torch.equal(domain, state.domain)):
            raise ValueError("v0.4 pair batch/band/domain mismatch")
        repeated = type(state.spectral)(
            state.spectral.query.repeat_interleave(t, 0),
            state.spectral.band_valid.repeat_interleave(t, 0),
            state.spectral.group_weights.repeat_interleave(t, 0),
            (state.spectral.sam_weights.repeat_interleave(t, 0)
             if state.spectral.sam_weights is not None else None),
            state.spectral.groups.repeat_interleave(t, 0),
            state.spectral.native.repeat_interleave(t, 0),
            (state.spectral.sam_image.repeat_interleave(t, 0)
             if state.spectral.sam_image is not None else None),
            state.spectral.domain.repeat_interleave(t, 0))
        dynamic = self._dynamic_pair_inputs(state, searches, band_mask, domain, repeated)
        if dynamic is None:
            search_groups, search_native, search_sam = self.tcsa.encode_search(
                searches.reshape(b * t, c, h, w), repeated,
                band_mask.repeat_interleave(t, 0), domain.repeat_interleave(t, 0))
            stems = state.stems[:, None].expand(b, t, g, *state.stems.shape[2:])
            stems = stems.reshape(b * t * g, *state.stems.shape[2:])
            template_prior = (state.sam_prior.repeat_interleave(t, 0)
                              if self.config.sam_enabled else None)
            cg_loss, band_ids = None, None
        else:
            (search_groups, search_native, search_sam, stems, template_prior,
             cg_loss, band_ids) = dynamic
        search_groups = self._hivit_input(search_groups)
        search_flat = search_groups.reshape(b * t * g, 3, h, w)
        visual = self.hivit.prepare_joint(search_flat, stems)
        nz, nx = self.hivit.backbone.pos_embed_z.shape[1], self.hivit.backbone.pos_embed_x.shape[1]
        if (nz, nx) != (64, 256) or nx != (h // 16) * (w // 16):
            raise ValueError("v0.4 requires 64+256 dense direct tokens")
        low = torch.cat((repeated.native, search_native), 1)
        vit = self.spectral_vit.prepare(repeated.native, search_native)
        if not self.config.sam_enabled:
            prior = None
        elif self.scfa is None:
            search_prior = self.sam_prior(search_sam)
        else:
            search_prior, grid = self.sam_prior(search_sam, return_grid=True)
            expected = h // 16, w // 16
            if tuple(grid) != expected or search_native.shape[1] != expected[0] * expected[1]:
                raise ValueError("search SAM FPN and native spectral grid differ")
        if self.config.sam_enabled:
            prior = torch.cat((template_prior, search_prior), 1)
        if self.scfa is not None and (prior.shape != (b * t, nz + nx, 256) or
                                      low.shape != (b * t, nz + nx, self.config.spectral_dim)):
            raise ValueError("SCFA joint template/search token layout differs")
        vit_ends = (2, 4) if self.config.vit_depth == 4 else (6, 12)
        hivit_starts = (0, 5)
        hivit_ends = (5, 12)
        vit_start = 0
        spectral_final = None
        for stage in range(2):
            visual = self.hivit.run_range(visual, hivit_starts[stage], hivit_ends[stage])
            vit = self.spectral_vit.run_range(vit, vit_start, vit_ends[stage])
            vit_start = vit_ends[stage]
            grouped = visual.reshape(b * t, g, nz + nx, 512)
            shared = low + self.deep_scale * self.vit_to_native(vit)
            grouped, vit = self.prompts[stage](grouped, shared, vit)
            if stage == 1:
                if self.scfa is not None:
                    # This is the final, reverse-BSSI-updated ViT state. Read
                    # it once and reuse the same S for SCFA, fusion and SCTM.
                    spectral_final = low + self.deep_scale * self.vit_to_native(
                        self.spectral_vit.finish(vit))
                    adapted_z = self.scfa(spectral_final[:, :nz], prior[:, :nz])
                    adapted_x = self.scfa(spectral_final[:, nz:], prior[:, nz:])
                    active_prior = torch.cat((adapted_z, adapted_x), 1)
                elif self.config.sam_enabled:
                    active_prior = prior
                if self.config.sam_enabled:
                    spectral_final, active_prior = self._adapt_final_prior(
                        spectral_final, active_prior, nz)
                    prior_groups = active_prior[:, None].expand(b * t, g, nz + nx, 256)
                    grouped = self.sam_injection(grouped.reshape(b * t * g, nz + nx, 512),
                                                  prior_groups.reshape(b * t * g, nz + nx, 256))
                    grouped = grouped.reshape(b * t, g, nz + nx, 512)
            visual = grouped.reshape(b * t * g, nz + nx, 512)
        visual = self.hivit.finish(self.hivit.run_range(visual, 12, 20))
        visual = visual.reshape(b, t, g, nz + nx, 512)
        template_visual = visual[:, :, :, :nz]
        visual = visual[:, :, :, -nx:]
        spectral = (spectral_final if spectral_final is not None else
                    low + self.deep_scale * self.vit_to_native(self.spectral_vit.finish(vit)))
        template_spectral = spectral[:, :nz].reshape(b, t, nz, self.config.spectral_dim)
        spectral = spectral[:, -nx:].reshape(b, t, nx, self.config.spectral_dim)
        if return_pack and getattr(self.config, 'stage', None) == 'p1_usstd':
            fused, weights = None, None
        else:
            fused, spectral, weights = self.group_fusion(visual, spectral, state.spectral.query)
        if return_pack:
            pack = dict(groups=visual, spectral=spectral, template_spectral=template_spectral,
                        template_condition=state.spectral.query, fused=fused, weights=weights,
                        cg_loss=cg_loss, band_ids=band_ids,
                        template_visual=template_visual,
                        native_template=low[:, :nz].reshape(b, t, nz, self.config.spectral_dim),
                        native_search=low[:, -nx:].reshape(b, t, nx, self.config.spectral_dim))
            if self.config.sam_enabled:
                pack['sam_template'] = active_prior[:, :nz].reshape(b, t, nz, 256)
                pack['sam_search'] = active_prior[:, -nx:].reshape(b, t, nx, 256)
            return pack
        return fused, spectral, weights

    def forward(self, template, searches, template_box=None, band_mask=None, domain=None,
                frame_ids=None, wavelengths=None):
        if searches.ndim != 5 or template.ndim != 4:
            raise ValueError("expected template [B,C,H,W], search [B,T,C,H,W]")
        b, t, c, h, w = searches.shape
        if t < 1 or template.shape[:2] != (b, c):
            raise ValueError("v0.4 template/search dimensions mismatch")
        state, history = self.encode_template(template, template_box, band_mask, domain)
        fused, spectral, _ = self._pair_features(state, searches, band_mask, domain)
        if self.config.revision == "implicit_slot":
            enhanced, _ = self.query_temporal.joint(fused, spectral, frame_ids=frame_ids)
        else:
            enhanced, _ = self.query_temporal.joint(fused, spectral, history.anchor,
                                                     frame_ids=frame_ids)
        feature = enhanced.reshape(b * t, 256, 512).transpose(1, 2).reshape(b * t, 512, h // 16, w // 16)
        output = self.head(feature)
        return [{key: value.reshape(b, t, *value.shape[1:])[:, slot]
                 for key, value in output.items()} for slot in range(t)]

    def forward_step(self, search, template_state, history, band_mask, domain,
                     frame_id, wavelengths=None, crop_box_image=None):
        b, c, h, w = search.shape
        fused, spectral, _ = self._pair_features(template_state, search[:, None],
                                                  band_mask, domain)
        enhanced, context = self.query_temporal.online(fused[:, 0], spectral[:, 0],
                                                        history, frame_id)
        return self.head(enhanced), context

    def append_history(self, history, context, box_crop_xyxy,
                       box_image_xyxy, frame_id, valid=None, detach=False):
        token, token_spec = context
        return self.query_temporal.append(history, token, token_spec, frame_id)

    def train(self, mode=True):
        super().train(mode)
        if self.config.frozen_hivit:
            self.hivit.eval()
        self.spectral_vit.train(mode)
        if self.sam_prior is not None:
            self.sam_prior.eval()
        return self
