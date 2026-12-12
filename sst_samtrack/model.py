from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from .spectral import TCSA, SpectralState
from .backbone import SAM2StageEncoder
from .temporal import SCTM, HistoryState, make_entry, BoxTokenEncoder
from .head import CenterHead
from .geometry import cxcywh_to_xyxy, crop_to_image


@dataclass
class ModelConfig:
    sam2_root: str
    checkpoint: str | None = None
    variant: str = "tiny"
    c_max: int = 25
    spectral_dim: int = 128
    frozen_backbone: bool = True
    target_condition: bool = True
    native_spectral: bool = True
    bssi: bool = True
    s_to_v: bool = True
    v_to_s: bool = True
    bssi_stages: tuple = (3, 4)
    temporal: bool = True
    spectral_bias: bool = True
    history: int = 4
    train_mode: str = "joint_bidirectional"
    context_drop: float = 0.1
    time_bias: bool = False


@dataclass
class TemplateState:
    spectral: object
    visual: torch.Tensor
    native: torch.Tensor
    box: torch.Tensor


@dataclass
class CurrentContext:
    visual: torch.Tensor
    spectral: torch.Tensor


class TemplateSearch(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Conv2d(dim, dim, 1)
        self.alpha = nn.Parameter(torch.tensor(.01))

    def forward(self, search, template, box):
        from .geometry import roi_grid_pool
        b, d, h, w = search.shape
        q = search.flatten(2).transpose(1, 2)
        # Every template grid token participates; ROI tokens emphasize the target area.
        k = torch.cat((template.flatten(2).transpose(1, 2), roi_grid_pool(template, box, 2)), 1)
        delta, _ = self.attn(self.norm(q), self.norm(k), self.norm(k), need_weights=False)
        return search + self.alpha * self.out(delta.transpose(1, 2).reshape(b, d, h, w))


class SSTSAMTrack(nn.Module):
    def __init__(self, config: ModelConfig, initialize_pretrained: bool = True):
        super().__init__()
        self.config = config
        self.spectral = TCSA(config.c_max, config.spectral_dim, condition=config.target_condition, native=config.native_spectral)
        self.backbone = SAM2StageEncoder(config.sam2_root, config.variant,
                                         config.checkpoint if initialize_pretrained else None,
                                         config.frozen_backbone, config.bssi, config.s_to_v, config.v_to_s,
                                         config.bssi_stages, config.spectral_dim)
        self.match = TemplateSearch()
        self.box_tokens = BoxTokenEncoder(spectral_dim=config.spectral_dim)
        self.temporal = SCTM(spectral_dim=config.spectral_dim, spectral_bias=config.spectral_bias,
                             time_bias=config.time_bias)
        self.head = CenterHead()

    def forward(self, template, searches, template_box, band_mask, domain, frame_ids=None,
                wavelengths=None):
        return self.forward_clip(template, searches, template_box, band_mask, domain,
                                 frame_ids=frame_ids, wavelengths=wavelengths)

    def encode_template(self, template, template_box, band_mask, domain, wavelengths=None, crop_box_image=None):
        state = self.spectral.encode_template(template, template_box, band_mask, domain, wavelengths)
        out = self.spectral.forward_search(template, state, band_mask, domain, wavelengths)
        visual, native, _ = self.backbone(out.projected, out.pyramid)
        if crop_box_image is None:
            crop_box_image = template_box
        frame_id = torch.full((template.shape[0],), -1, dtype=torch.long, device=template.device)
        anchor = make_entry(visual, native, template_box, crop_box_image, frame_id, encoder=self.box_tokens)
        return TemplateState(state, visual, native, template_box), HistoryState(anchor)

    def forward_step(self, search, template_state, history, band_mask, domain, frame_id,
                     wavelengths=None, crop_box_image=None):
        out = self.spectral.forward_search(search, template_state.spectral, band_mask, domain, wavelengths)
        visual, native, _ = self.backbone(out.projected, out.pyramid)
        pre_temporal = self.match(visual, template_state.visual, template_state.box)
        enhanced = self.temporal(pre_temporal, native, history, frame_id) if self.config.temporal else pre_temporal
        result = self.head(enhanced)
        result["band_weights"] = out.weights
        return result, CurrentContext(pre_temporal, native)

    def append_history(self, history, context, box_crop_xyxy, box_image_xyxy, frame_id, valid=None, detach=False):
        entry = make_entry(context.visual, context.spectral, box_crop_xyxy, box_image_xyxy, frame_id, valid,
                           encoder=self.box_tokens)
        next_state = history.append(entry, self.config.history)
        return next_state.detach() if detach else next_state

    def encode_searches(self, searches, template_state, band_mask, domain, wavelengths=None):
        if searches.ndim != 5:
            raise ValueError("searches must be [B,T,C,H,W]")
        b, t, c, h, w = searches.shape
        flat = searches.reshape(b * t, c, h, w)
        repeated = SpectralState(template_state.spectral.query.repeat_interleave(t, 0),
                                 template_state.spectral.template_weights.repeat_interleave(t, 0))
        repeated_mask = band_mask.repeat_interleave(t, 0)
        repeated_domain = domain.repeat_interleave(t, 0)
        repeated_waves = wavelengths.repeat_interleave(t, 0) if wavelengths is not None else None
        output = self.spectral.forward_search(flat, repeated, repeated_mask, repeated_domain, repeated_waves)
        visual, native, _ = self.backbone(output.projected, output.pyramid)
        template_visual = template_state.visual.repeat_interleave(t, 0)
        template_box = template_state.box.repeat_interleave(t, 0)
        matched = self.match(visual, template_visual, template_box)
        return matched.reshape(b, t, *matched.shape[1:]), native.reshape(b, t, *native.shape[1:])

    def forward_clip(self, template, searches, template_box, band_mask, domain, frame_ids=None,
                     wavelengths=None):
        if searches.ndim != 5:
            raise ValueError("searches must be [B,T,C,H,W]")
        b, t = searches.shape[:2]
        if frame_ids is not None and frame_ids.shape != (b, t):
            raise ValueError("frame_ids must be [B,T]")
        template_state, history = self.encode_template(template, template_box, band_mask, domain, wavelengths)
        visual, native = self.encode_searches(searches, template_state, band_mask, domain, wavelengths)
        flat_visual = visual.reshape(b * t, *visual.shape[2:])
        flat_native = native.reshape(b * t, *native.shape[2:])
        # Preliminary GT-free decoding reuses the final head. Keep its BatchNorm
        # running statistics unchanged; only the final supervised call updates them.
        was_training = self.head.training
        try:
            self.head.eval()
            with torch.no_grad():
                preliminary = self.head.decode(self.head(flat_visual), use_hann=True)
                prelim_xyxy = cxcywh_to_xyxy(preliminary).clamp(0, 1)
        finally:
            self.head.train(was_training)
        token_v, token_s = self.box_tokens(flat_visual, flat_native, prelim_xyxy)
        p = token_v.shape[1]
        if self.config.temporal:
            enhanced = self.temporal.forward_joint(
                visual, native, history.anchor,
                token_v.reshape(b, t, p, -1), token_s.reshape(b, t, p, -1),
                frame_ids=frame_ids, mode=self.config.train_mode,
                context_drop=self.config.context_drop)
        else:
            enhanced = visual
        final = self.head(enhanced.reshape(b * t, *enhanced.shape[2:]))
        return [{k: value.reshape(b, t, *value.shape[1:])[:, i] for k, value in final.items()}
                for i in range(t)]
