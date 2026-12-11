"""Stage-wise wrapper around an external, pinned SAM2.1 image encoder."""
import hashlib
import importlib
import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F


class BSSIBlock(nn.Module):
    def __init__(self, visual_dim, spectral_dim=128, inner_dim=128, heads=4, s_to_v=True, v_to_s=True):
        super().__init__()
        self.s_to_v, self.v_to_s = s_to_v, v_to_s
        self.v_in = nn.Conv2d(visual_dim, inner_dim, 1)
        self.s_in = nn.Conv2d(spectral_dim, inner_dim, 1)
        self.v_out = nn.Conv2d(inner_dim, visual_dim, 1)
        self.s_out = nn.Conv2d(inner_dim, spectral_dim, 1)
        self.v_norm, self.s_norm = nn.LayerNorm(inner_dim), nn.LayerNorm(inner_dim)
        self.sv = nn.MultiheadAttention(inner_dim, heads, batch_first=True)
        self.vs = nn.MultiheadAttention(inner_dim, heads, batch_first=True)
        self.alpha = nn.Parameter(torch.tensor(.01))
        self.beta = nn.Parameter(torch.tensor(.01))

    def forward(self, visual, spectral):
        if spectral.shape[-2:] != visual.shape[-2:]:
            spectral = F.interpolate(spectral, size=visual.shape[-2:], mode="bilinear", align_corners=False)
        b, _, h, w = visual.shape
        v = self.v_in(visual).flatten(2).transpose(1, 2)
        s = self.s_in(spectral).flatten(2).transpose(1, 2)
        if self.s_to_v:
            delta, _ = self.sv(self.v_norm(v), self.s_norm(s), self.s_norm(s), need_weights=False)
            visual = visual + self.alpha * self.v_out(delta.transpose(1, 2).reshape(b, -1, h, w))
            v = self.v_in(visual).flatten(2).transpose(1, 2)
        if self.v_to_s:
            delta, _ = self.vs(self.s_norm(s), self.v_norm(v), self.v_norm(v), need_weights=False)
            spectral = spectral + self.beta * self.s_out(delta.transpose(1, 2).reshape(b, -1, h, w))
        return visual, spectral


class SAM2StageEncoder(nn.Module):
    def __init__(self, sam2_root, variant="tiny", checkpoint=None, frozen=True,
                 bssi=True, s_to_v=True, v_to_s=True, stages=(3, 4), spectral_dim=128):
        super().__init__()
        root = Path(sam2_root).resolve()
        if not (root / "sam2" / "modeling" / "backbones" / "hieradet.py").is_file():
            raise FileNotFoundError(f"SAM2 package not found under {root}")
        sys.path.insert(0, str(root)) if str(root) not in sys.path else None
        hiera = importlib.import_module("sam2.modeling.backbones.hieradet")
        enc = importlib.import_module("sam2.modeling.backbones.image_encoder")
        pos = importlib.import_module("sam2.modeling.position_encoding")
        self.sam2_file = importlib.import_module("sam2").__file__
        settings = {
            "tiny": dict(embed_dim=96, num_heads=1, stages=(1, 2, 7, 2), global_att_blocks=(5, 7, 9), window_pos_embed_bkg_spatial_size=(7, 7)),
            "small": dict(embed_dim=96, num_heads=1, stages=(1, 2, 11, 2), global_att_blocks=(7, 10, 13), window_pos_embed_bkg_spatial_size=(7, 7)),
            "base_plus": dict(embed_dim=112, num_heads=2),
        }
        if variant not in settings:
            raise ValueError(f"unknown SAM2.1 variant: {variant}")
        self.trunk = hiera.Hiera(**settings[variant])
        self.neck = enc.FpnNeck(pos.PositionEmbeddingSine(num_pos_feats=256, normalize=True), 256,
                                self.trunk.channel_list, fpn_top_down_levels=(2, 3), fpn_interp_model="nearest")
        self.load_report = self._load(checkpoint) if checkpoint else None
        self.frozen = frozen
        if frozen:
            for p in self.trunk.parameters(): p.requires_grad_(False)
            for p in self.neck.parameters(): p.requires_grad_(False)
        channels = {3: self.trunk.channel_list[1], 4: self.trunk.channel_list[0]}
        self.interactions = nn.ModuleDict({str(s): BSSIBlock(channels[s], spectral_dim, s_to_v=s_to_v, v_to_s=v_to_s)
                                           for s in stages if bssi})
        self.spectral_merge = nn.Conv2d(spectral_dim * 2, spectral_dim, 1)
        self.fusion = nn.Sequential(nn.Conv2d(256 + spectral_dim, 256, 1), nn.GELU())
        self.register_buffer("pixel_mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("pixel_std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def _load(self, path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = torch.load(path, map_location="cpu")
        state = raw.get("model", raw)
        own = {"trunk." + k: v for k, v in self.trunk.state_dict().items()}
        own.update({"neck." + k: v for k, v in self.neck.state_dict().items()})
        matched, mismatched = {}, []
        for key, value in own.items():
            source = "image_encoder." + key
            if source in state and tuple(state[source].shape) == tuple(value.shape):
                matched[key] = state[source]
            else:
                mismatched.append(source)
        coverage = len(matched) / len(own)
        if coverage < .98:
            raise RuntimeError(f"SAM2.1 image encoder coverage {coverage:.2%}; {len(mismatched)} missing/mismatched keys")
        self.trunk.load_state_dict({k[6:]: v for k, v in matched.items() if k.startswith("trunk.")}, strict=True)
        self.neck.load_state_dict({k[5:]: v for k, v in matched.items() if k.startswith("neck.")}, strict=True)
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return dict(checkpoint=str(path.resolve()), sha256=digest.hexdigest(), matched=len(matched),
                    total=len(own), coverage=coverage, missing=mismatched)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.trunk.eval()
            self.neck.eval()
        return self

    def original_encoder(self, projected):
        """Official trunk then official neck, for numerical parity tests."""
        return self.neck(self.trunk((projected - self.pixel_mean) / self.pixel_std))[0]

    def forward(self, projected, spectral_pyramid):
        if projected.shape[1] != 3:
            raise ValueError("SAM2 requires three projected channels")
        # Frozen weights still run with autograd so TCSA receives gradients.
        x = self.trunk.patch_embed((projected - self.pixel_mean) / self.pixel_std)
        x = x + self.trunk._get_pos_embed(x.shape[1:3])
        outputs = []
        r = spectral_pyramid[0]
        for i, block in enumerate(self.trunk.blocks):
            x = block(x)
            if i in self.trunk.stage_ends:
                stage = self.trunk.stage_ends.index(i) + 1
                visual = x.permute(0, 3, 1, 2)
                if stage >= 3:
                    native = F.interpolate(spectral_pyramid[stage - 1], size=visual.shape[-2:], mode="bilinear", align_corners=False)
                    r = self.spectral_merge(torch.cat((F.interpolate(r, size=visual.shape[-2:], mode="bilinear", align_corners=False), native), 1))
                    if str(stage) in self.interactions:
                        visual, r = self.interactions[str(stage)](visual, r)
                        x = visual.permute(0, 2, 3, 1)
                outputs.append(visual)
        fpn, _ = self.neck(outputs)
        selected = fpn[2]  # stride 16, true for audited Hiera configs.
        spectral = F.interpolate(r if "4" not in self.interactions else spectral_pyramid[2],
                                 size=selected.shape[-2:], mode="bilinear", align_corners=False)
        # Stage-3 spectral feedback remains available even after stage-4 processing.
        if "4" in self.interactions:
            spectral = F.interpolate(r, size=selected.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fusion(torch.cat((selected, spectral), 1))
        return fused, spectral, fpn
