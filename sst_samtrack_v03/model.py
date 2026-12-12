"""P1 v0.3 single-group tracking baseline, isolated from the v0.2 model.

The V1 path deliberately uses the *tracking* HiViT joint Z/X encoder and its
complete pretrained 512-channel CenterPredictor. Later v0.3 stages add
spectral prompts, SAM prior and query temporal context through this boundary.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from lib.config.csstrack.config import cfg as baseline_cfg
from sst_samtrack.head import CenterHead
from .hivit_tracking_backbone import TrackingHiViT
from .spectral import TCSA
from .interaction import SpectralPrompt, GroupFusion
from .sam_prior import SAMSpatialPrior, SAMTrackingInjection
from .query_temporal import QueryTemporal, HistoryState


@dataclass
class V03Config:
    c_max: int = 25
    frozen_hivit: bool = True
    group_count: int = 1
    mode: str = "V1"
    spectral_dim: int = 128
    prompt_blocks: tuple = (5, 12)
    sam2_root: str | None = None
    sam_variant: str = "tiny"
    sam_checkpoint: str | None = None
    context_drop: float = .1
    history: int = 4
    hivit_input_norm: bool = False
    projection_version: str = "smooth_centers"
    legacy_optional_branches: bool = False


@dataclass
class V03TemplateState:
    groups: torch.Tensor
    stems: tuple
    spectral: object | None
    sam_prior: torch.Tensor | None
    box: torch.Tensor


class SSTSAMTrackV03(nn.Module):
    def __init__(self, config: V03Config, cfg=None, initialize_pretrained=True):
        super().__init__()
        if config.mode not in {"V1", "V2", "V3", "V4", "V5", "V6"}:
            raise ValueError("unknown v0.3 ablation mode")
        if config.mode == "V1" and config.group_count != 1:
            raise ValueError("V1 requires a single fixed band group")
        if config.group_count < 1:
            raise ValueError("group_count must be positive")
        self.config = config
        cfg = cfg or baseline_cfg
        if cfg.MODEL.BACKBONE.CAT_MODE != "direct":
            raise ValueError("v0.3 spectral prompts currently require audited direct CAT_MODE")
        self.hivit = TrackingHiViT(cfg)
        self.head = CenterHead(dim=512, hidden=cfg.MODEL.HEAD.NUM_CHANNELS,
                               feat_sz=cfg.DATA.SEARCH.SIZE // cfg.MODEL.BACKBONE.STRIDE)
        if config.mode != "V1":
            self.tcsa = TCSA(config.c_max, config.group_count,
                             spectral_dim=config.spectral_dim,
                             use_native=config.mode != "V2" or config.legacy_optional_branches,
                             use_sam=config.mode in {"V4", "V6"} or config.legacy_optional_branches,
                             projection_version=config.projection_version)
            if config.mode == "V2":
                self.group_score = nn.Linear(512, 1)
            else:
                self.prompts = nn.ModuleDict({str(index): SpectralPrompt(spectral_dim=config.spectral_dim)
                                              for index in config.prompt_blocks})
                self.group_fusion = GroupFusion(spectral_dim=config.spectral_dim)
        if config.mode in {"V4", "V6"}:
            if not config.sam2_root:
                raise ValueError("SAM2 source root is required for V4/V6")
            self.sam_prior = SAMSpatialPrior(config.sam2_root, config.sam_variant,
                                              config.sam_checkpoint if initialize_pretrained else None)
            self.sam_injection = SAMTrackingInjection()
        if config.mode in {"V5", "V6"}:
            self.query_temporal = QueryTemporal(config.spectral_dim, config.context_drop,
                                                 config.history)
        if config.frozen_hivit:
            for parameter in self.hivit.parameters():
                parameter.requires_grad_(False)
            self.hivit.eval()

    @staticmethod
    def _single_group(images, band_mask):
        # Fixed-position V1 control, chosen per valid-band count. All v0.3
        # native-band handling and target-conditioned grouping belong to P2.
        b, c, h, w = images.shape
        if band_mask.shape != (b, c) or not band_mask.any(-1).all():
            raise ValueError("band_mask must mark at least one valid band per sample")
        valid = band_mask.long().sum(-1)
        if not torch.equal(band_mask, torch.arange(c, device=images.device)[None] < valid[:, None]):
            raise ValueError("V1 fixed projection expects contiguous valid bands")
        indices = torch.stack((torch.zeros_like(valid), (valid - 1) // 2, valid - 1), -1)
        return images.gather(1, indices[:, :, None, None].expand(-1, -1, h, w))

    def _hivit_input(self, groups):
        """Apply the inherited three-channel tracker normalization per group.

        The flag is saved in V03Config, so existing raw-input checkpoints keep
        their original inference behavior. Native spectral and SAM inputs stay
        in their own radiometric domains.
        """
        if not self.config.hivit_input_norm:
            return groups
        shape = (1,) * (groups.ndim - 3) + (3, 1, 1)
        mean = groups.new_tensor((.485, .456, .406)).view(shape)
        std = groups.new_tensor((.229, .224, .225)).view(shape)
        return (groups - mean) / std

    def forward(self, template, searches, template_box, band_mask, domain=None,
                frame_ids=None, wavelengths=None):
        if searches.ndim != 5 or template.ndim != 4:
            raise ValueError("expected template [B,C,H,W], searches [B,T,C,H,W]")
        b, t, c, h, w = searches.shape
        if t < 1 or template.shape[:2] != (b, c):
            raise ValueError("template/search batch or band contract mismatch")
        if self.config.mode == "V1":
            template_rgb = self._hivit_input(self._single_group(template, band_mask))
            search_rgb = self._hivit_input(self._single_group(
                searches.reshape(b * t, c, h, w), band_mask.repeat_interleave(t, dim=0)))
            template_stem = self.hivit.encode_template_stem(template_rgb)
            tokens = self.hivit(template_rgb.repeat_interleave(t, dim=0), search_rgb,
                                template_stem=template_stem.repeat_interleave(t, 0))
            fused_search = tokens[:, -self.hivit.backbone.pos_embed_x.shape[1]:]
        else:
            state = self.tcsa.encode_template(template, template_box, band_mask)
            template_groups = self._hivit_input(state.groups)
            repeated_mask = band_mask.repeat_interleave(t, 0)
            repeated_state = type(state)(state.query.repeat_interleave(t, 0),
                                         state.band_valid.repeat_interleave(t, 0),
                                         state.group_weights.repeat_interleave(t, 0),
                                         state.sam_weights.repeat_interleave(t, 0)
                                         if state.sam_weights is not None else None,
                                         state.groups.repeat_interleave(t, 0),
                                         state.native.repeat_interleave(t, 0)
                                         if state.native is not None else None,
                                         state.sam_image.repeat_interleave(t, 0)
                                         if state.sam_image is not None else None)
            search_groups, search_native, search_sam = self.tcsa.encode_search(
                searches.reshape(b*t,c,h,w), repeated_state, repeated_mask)
            search_groups = self._hivit_input(search_groups)
            sam_pair = None
            if self.config.mode in {"V4", "V6"}:
                template_prior = self.sam_prior(state.sam_image)
                search_prior = self.sam_prior(search_sam)
                sam_pair = torch.cat((template_prior.repeat_interleave(t,0), search_prior),1)
            visual_parts, native_parts, template_stems = [], [], []
            for group in range(self.config.group_count):
                template_stem = self.hivit.encode_template_stem(template_groups[:,group])
                template_stems.append(template_stem)
                if self.config.mode != "V2":
                    spectral = [torch.cat((repeated_state.native, search_native), 1)]
                    def hook(index, joint, nz, nx, cat_mode):
                        if str(index) in self.prompts:
                            joint, spectral[0] = self.prompts[str(index)](joint, spectral[0])
                        if sam_pair is not None and index == self.config.prompt_blocks[-1]:
                            joint = self.sam_injection(joint, sam_pair)
                        return joint
                else:
                    hook = None
                pair = self.hivit(template_groups[:, group].repeat_interleave(t, 0),
                                  search_groups[:, group],
                                  hook=hook,
                                  template_stem=template_stem.repeat_interleave(t,0))
                nx = self.hivit.backbone.pos_embed_x.shape[1]
                visual_parts.append(pair[:, -nx:].reshape(b,t,nx,512))
                if self.config.mode != "V2":
                    native_parts.append(spectral[0][:, -nx:].reshape(b,t,nx,self.config.spectral_dim))
            groups = torch.stack(visual_parts, 2)
            if self.config.mode == "V2":
                weights = self.group_score(groups).softmax(2)
                fused_search = (weights * groups).sum(2)
            else:
                native_groups = torch.stack(native_parts, 2)
                fused_search, fused_native, _ = self.group_fusion(groups, native_groups, state.query)
                if self.config.mode in {"V5", "V6"}:
                    anchor = self.query_temporal.make_anchor(template_stems[0], state.native,
                                                              template_box, state.query)
                    fused_search, _ = self.query_temporal.joint(
                        fused_search, fused_native, anchor, frame_ids=frame_ids)
            fused_search = fused_search.reshape(b*t,-1,512)
        nx = self.hivit.backbone.pos_embed_x.shape[1]
        if fused_search.shape[1] != nx or nx != (h // 16) * (w // 16):
            raise ValueError("HiViT search token/grid mismatch")
        feature = fused_search.transpose(1, 2).reshape(b * t, 512, h // 16, w // 16)
        output = self.head(feature)
        return [{key: value.reshape(b, t, *value.shape[1:])[:, index]
                 for key, value in output.items()} for index in range(t)]

    def encode_template(self, template, template_box, band_mask, domain=None,
                        wavelengths=None, crop_box_image=None):
        if self.config.mode == "V1":
            groups = self._hivit_input(self._single_group(template, band_mask))[:,None]
            spectral = prior = history = None
        else:
            spectral = self.tcsa.encode_template(template, template_box, band_mask)
            groups = self._hivit_input(spectral.groups)
            prior = self.sam_prior(spectral.sam_image) if self.config.mode in {"V4","V6"} else None
            stems = tuple(self.hivit.encode_template_stem(groups[:,group])
                          for group in range(groups.shape[1]))
            if self.config.mode in {"V5","V6"}:
                anchor = self.query_temporal.make_anchor(stems[0], spectral.native,
                                                          template_box, spectral.query)
                history = HistoryState(anchor)
            else:
                history = None
        if self.config.mode == "V1":
            stems = (self.hivit.encode_template_stem(groups[:,0]),)
        return V03TemplateState(groups, stems, spectral, prior, template_box), history

    def forward_step(self, search, template_state, history, band_mask, domain,
                     frame_id, wavelengths=None, crop_box_image=None):
        b,c,h,w = search.shape
        if self.config.mode == "V1":
            groups = self._hivit_input(self._single_group(search, band_mask))[:,None]
            native = None
        else:
            groups, native, sam_image = self.tcsa.encode_search(search,
                                                                  template_state.spectral, band_mask)
            groups = self._hivit_input(groups)
        sam_pair = None
        if self.config.mode in {"V4","V6"}:
            sam_pair = torch.cat((template_state.sam_prior, self.sam_prior(sam_image)), 1)
        visual_parts, native_parts = [], []
        for group in range(groups.shape[1]):
            if self.config.mode not in {"V1","V2"}:
                spectral = [torch.cat((template_state.spectral.native, native), 1)]
                def hook(index, joint, nz, nx, cat_mode):
                    if str(index) in self.prompts:
                        joint, spectral[0] = self.prompts[str(index)](joint,spectral[0])
                    if sam_pair is not None and index == self.config.prompt_blocks[-1]:
                        joint = self.sam_injection(joint,sam_pair)
                    return joint
            else:
                hook = None
            pair = self.hivit(template_state.groups[:,group], groups[:,group], hook=hook,
                              template_stem=template_state.stems[group])
            nx = self.hivit.backbone.pos_embed_x.shape[1]
            visual_parts.append(pair[:,-nx:])
            if self.config.mode not in {"V1","V2"}:
                native_parts.append(spectral[0][:,-nx:])
        if self.config.mode == "V1":
            dense = visual_parts[0]
            dense_native = None
        elif self.config.mode == "V2":
            stacked = torch.stack(visual_parts, 1)
            dense = (self.group_score(stacked).softmax(1) * stacked).sum(1)
            dense_native = None
        else:
            dense, dense_native, _ = self.group_fusion(
                torch.stack(visual_parts,1)[:,None],
                torch.stack(native_parts,1)[:,None],template_state.spectral.query)
            dense, dense_native = dense[:,0], dense_native[:,0]
        context = None
        if self.config.mode in {"V5","V6"}:
            enhanced, context = self.query_temporal.online(dense, dense_native,
                                                            history, frame_id)
            feature = enhanced
        else:
            feature = dense.transpose(1,2).reshape(b,512,h//16,w//16)
        return self.head(feature), context

    def append_history(self, history, context, box_crop_xyxy,
                       box_image_xyxy, frame_id, valid=None, detach=False):
        if self.config.mode not in {"V5","V6"}:
            return history
        token, token_spec = context
        return self.query_temporal.append(history, token, token_spec, frame_id)

    def train(self, mode=True):
        super().train(mode)
        if self.config.frozen_hivit:
            self.hivit.eval()
        return self
