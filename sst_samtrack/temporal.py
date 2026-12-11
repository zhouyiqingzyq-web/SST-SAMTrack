from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import roi_grid_pool


class BoxTokenEncoder(nn.Module):
    def __init__(self, dim=256, spectral_dim=128, roi_size=2):
        super().__init__()
        self.roi_size = roi_size
        self.visual_norm = nn.LayerNorm(dim)
        self.spectral_norm = nn.LayerNorm(spectral_dim)
        self.visual_proj = nn.Linear(dim, dim)
        self.spectral_proj = nn.Linear(spectral_dim, spectral_dim)
        self.visual_scale = nn.Parameter(torch.tensor(.01))
        self.spectral_scale = nn.Parameter(torch.tensor(.01))

    def forward(self, visual, spectral, box_crop):
        v = roi_grid_pool(visual, box_crop.detach(), self.roi_size)
        s = roi_grid_pool(spectral, box_crop.detach(), self.roi_size)
        return (v + self.visual_scale * self.visual_proj(self.visual_norm(v)),
                s + self.spectral_scale * self.spectral_proj(self.spectral_norm(s)))


@dataclass(frozen=True)
class MemoryEntry:
    visual: torch.Tensor  # [B,P,D]
    spectral: torch.Tensor  # [B,P,Ds]
    box_image: torch.Tensor  # [B,4] normalized xyxy
    frame_id: torch.Tensor  # [B]
    valid: torch.Tensor  # [B]


@dataclass(frozen=True)
class HistoryState:
    anchor: MemoryEntry
    recent: tuple = ()

    def append(self, entry, capacity):
        return HistoryState(self.anchor, (self.recent + (entry,))[-capacity:] if capacity else ())

    def detach(self):
        def one(e):
            return MemoryEntry(e.visual.detach(), e.spectral.detach(), e.box_image.detach(), e.frame_id, e.valid)
        return HistoryState(one(self.anchor), tuple(one(e) for e in self.recent))


def make_entry(visual, spectral, box_crop, box_image, frame_id, valid=None, roi_size=2, encoder=None):
    b = visual.shape[0]
    if valid is None:
        valid = torch.ones(b, device=visual.device, dtype=torch.bool)
    tokens = encoder(visual, spectral, box_crop) if encoder is not None else (
        roi_grid_pool(visual, box_crop.detach(), roi_size), roi_grid_pool(spectral, box_crop.detach(), roi_size))
    return MemoryEntry(tokens[0], tokens[1],
                       box_image.detach(), frame_id.long(), valid.bool())


class SCTM(nn.Module):
    def __init__(self, dim=256, spectral_dim=128, heads=8, max_age=64, spectral_bias=True,
                 time_bias=False):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must divide heads")
        self.dim, self.heads = dim, heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.qs = nn.Linear(spectral_dim, spectral_dim)
        self.ks = nn.Linear(spectral_dim, spectral_dim)
        self.time_bias = nn.Embedding(max_age + 1, heads)
        self.gamma = nn.Parameter(torch.tensor(.05))
        self.alpha = nn.Parameter(torch.tensor(.01))
        self.spectral_bias = spectral_bias
        self.use_time_bias = time_bias
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Conv2d(dim, dim * 2, 1), nn.GELU(), nn.Conv2d(dim * 2, dim, 1))
        self.ffn_scale = nn.Parameter(torch.tensor(.01))

    def _attend(self, visual, spectral, memories, spectral_mem, allowed, age=None):
        b, d, h, w = visual.shape
        q = self.norm(visual.flatten(2).transpose(1, 2))
        qh = self.q(q).reshape(b, h * w, self.heads, d // self.heads).transpose(1, 2)
        kh = self.k(memories).reshape(b, -1, self.heads, d // self.heads).transpose(1, 2)
        vh = self.v(memories).reshape(b, -1, self.heads, d // self.heads).transpose(1, 2)
        logits = (qh @ kh.transpose(-1, -2)) / (d // self.heads) ** .5
        if self.use_time_bias:
            if age is None:
                raise ValueError("time bias requires real frame age")
            logits = logits + self.time_bias(age.clamp(0, self.time_bias.num_embeddings - 1)).permute(0, 2, 1)[:, :, None]
        if self.spectral_bias:
            sq = F.normalize(self.qs(spectral.flatten(2).transpose(1, 2)), dim=-1)
            sk = F.normalize(self.ks(spectral_mem), dim=-1)
            logits = logits + self.gamma * (sq @ sk.transpose(-1, -2))[:, None]
        logits = logits.masked_fill(~allowed[:, None, None], torch.finfo(logits.dtype).min)
        attention = logits.softmax(-1)
        attention = attention * allowed[:, None, None]
        attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-8)
        delta = self.out((attention @ vh).transpose(1, 2).reshape(b, h * w, d))
        delta = delta.transpose(1, 2).reshape(b, d, h, w)
        y = visual + self.alpha * delta
        updated = y + self.ffn_scale * self.ffn(y)
        return torch.where(allowed.any(-1)[:, None, None, None], updated, visual)

    def forward(self, visual, spectral, history, frame_id):
        """Online single-query causal path; current frame must be newer than used context."""
        entries = (history.anchor,) + history.recent
        p = entries[0].visual.shape[1]
        memories = torch.cat([e.visual for e in entries], 1)
        spectral_mem = torch.cat([e.spectral for e in entries], 1)
        ids = torch.stack([e.frame_id for e in entries], 1)
        valid = torch.stack([e.valid for e in entries], 1)
        allowed = (valid & (ids < frame_id[:, None])).repeat_interleave(p, dim=1)
        age = (frame_id[:, None] - ids).repeat_interleave(p, dim=1) if self.use_time_bias else None
        return self._attend(visual, spectral, memories, spectral_mem, allowed, age)

    def forward_joint(self, visual, spectral, anchor, search_visual, search_spectral,
                      frame_ids=None, mode="joint_bidirectional", context_drop=0.0,
                      search_valid=None):
        """Parallel all-search attention; slots stay in their input order."""
        if visual.ndim != 5 or spectral.shape[:2] != visual.shape[:2]:
            raise ValueError("visual and spectral must be [B,T,C,H,W]")
        b, t, d, h, w = visual.shape
        if search_visual.shape[:2] != (b, t) or search_spectral.shape[:2] != (b, t):
            raise ValueError("search contexts must be [B,T,P,D]")
        if mode not in {"joint_bidirectional", "parallel_causal"}:
            raise ValueError(f"invalid train mode: {mode}")
        if mode == "parallel_causal" and frame_ids is None:
            raise ValueError("parallel_causal requires real frame ids")
        if frame_ids is not None and frame_ids.shape != (b, t):
            raise ValueError("frame_ids must be [B,T]")
        p = anchor.visual.shape[1]
        pool_v = torch.cat((anchor.visual[:, None], search_visual), 1)
        pool_s = torch.cat((anchor.spectral[:, None], search_spectral), 1)
        if pool_v.shape[2] != p or pool_s.shape[2] != p:
            raise ValueError("anchor and search ROI sizes differ")
        if search_valid is None:
            search_valid = torch.ones(b, t, device=visual.device, dtype=torch.bool)
        slots = torch.arange(t, device=visual.device)
        allowed_search = (slots[:, None] != slots[None, :])[None].expand(b, -1, -1).clone()
        allowed_search &= search_valid[:, None, :]
        if frame_ids is not None:
            allowed_search &= frame_ids[:, :, None] != frame_ids[:, None, :]
            if mode == "parallel_causal":
                allowed_search &= frame_ids[:, None, :] < frame_ids[:, :, None]
        if self.training and context_drop > 0:
            keep = torch.rand(b, t, device=visual.device) >= context_drop
            allowed_search &= keep[:, None, :]
        anchor_allowed = anchor.valid[:, None, None].expand(b, t, 1)
        if mode == "parallel_causal":
            anchor_allowed = anchor_allowed & (anchor.frame_id[:, None, None] < frame_ids[:, :, None])
        allowed = torch.cat((anchor_allowed, allowed_search), -1).repeat_interleave(p, dim=-1)
        memory_v = pool_v[:, None].expand(b, t, t + 1, p, d).reshape(b * t, (t + 1) * p, d)
        ds = search_spectral.shape[-1]
        memory_s = pool_s[:, None].expand(b, t, t + 1, p, ds).reshape(b * t, (t + 1) * p, ds)
        age = None
        if self.use_time_bias:
            if frame_ids is None:
                raise ValueError("time bias requires real frame ids")
            context_ids = torch.cat((anchor.frame_id[:, None], frame_ids), 1)
            age = (frame_ids[:, :, None] - context_ids[:, None, :]).repeat_interleave(p, -1).reshape(b * t, -1)
        out = self._attend(visual.reshape(b * t, d, h, w), spectral.reshape(b * t, ds, h, w),
                           memory_v, memory_s, allowed.reshape(b * t, -1), age)
        return out.reshape(b, t, d, h, w)
