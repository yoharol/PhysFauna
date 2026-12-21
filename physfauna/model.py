"""Factorized Temporal Transformer for quadruped 3D reconstruction in Gravity-View space."""
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .kinematics import fk_17pts, rot6d_to_mat, safe_normalize


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        if T <= self.pe.shape[1]:
            return x + self.pe[:, :T]
        # Interpolate cleanly if inference clip exceeds max_len
        pe = F.interpolate(self.pe.transpose(1, 2), size=T, mode="linear", align_corners=False).transpose(1, 2)
        return x + pe


class QuadrupedReconTransformer(nn.Module):
    """
    Predicts clip-constant morphology (23), per-frame Gravity-View root orientation/velocity/height,
    14 local bone unit directions, 4 foot contact probabilities, and camera-space root translation.
    """

    def __init__(
        self,
        in_dim: int = 133,
        d_model: int = 384,
        nhead: int = 8,
        num_layers: int = 8,
        dim_feedforward: int = 1536,
        dropout: float = 0.1,
        use_vis_features: bool = False,
        vis_dim: int = 768,
        vis_num_tokens: int = 6,
        predict_cam_corr: bool = False,
    ):
        super().__init__()
        self.use_vis_features = bool(use_vis_features)
        self.predict_cam_corr = bool(predict_cam_corr)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        if self.use_vis_features:
            raise NotImplementedError("Visual feature fusion is omitted from the lightweight inference package.")
        self.vis_adapter = None
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=512)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, norm=nn.LayerNorm(d_model))

        # Clip-constant morphology head via attention pooling over valid frames
        self.morph_attn = nn.Linear(d_model, 1)
        self.morph_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 23),
        )

        # Per-frame structured heads
        self.rot_head = nn.Linear(d_model, 6)
        self.vel_head = nn.Linear(d_model, 2)
        self.z_head = nn.Linear(d_model, 1)
        self.dirs_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 14 * 3),
        )
        self.contact_head = nn.Linear(d_model, 4)
        self.root_cam_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        if self.predict_cam_corr:
            self.cam_corr_head = nn.Linear(d_model, 2)
            nn.init.zeros_(self.cam_corr_head.weight)
            nn.init.zeros_(self.cam_corr_head.bias)
        else:
            self.cam_corr_head = None

        # Initialize positive bone-length biases close to quadruped defaults in S_clip units
        with torch.no_grad():
            self.z_head.bias.fill_(0.5)
            # root_cam Z bias around +4.5 S_clip in front of camera
            self.root_cam_head[-1].bias.copy_(torch.tensor([0.0, 0.0, 4.5]))

    def _raw_morph_to_phys(self, raw: torch.Tensor) -> torch.Tensor:
        """Enforce positive constant bone lengths [12:20] and positive eye lateral separation [21]."""
        part0 = raw[:, :12]
        lens = F.softplus(raw[:, 12:20] + 0.5) * 0.4 + 0.02
        eye0 = raw[:, 20:21]
        eye_lat = F.softplus(raw[:, 21:22] - 1.5) * 0.25 + 0.01
        eye2 = raw[:, 22:23]
        return torch.cat([part0, lens, eye0, eye_lat, eye2], dim=-1)

    def forward(
        self,
        feat: torch.Tensor,
        valid_mask: torch.Tensor = None,
        vis_feat: Optional[torch.Tensor] = None,
        vis_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        feat: (B, T, 133), valid_mask: (B, T) bool, optional vis_feat: (B, T, 6, 768), vis_mask: (B, T).
        """
        B, T, _ = feat.shape
        if valid_mask is None:
            valid_mask = torch.ones(B, T, dtype=torch.bool, device=feat.device)

        x_in = self.in_proj(feat)
        if self.vis_adapter is not None:
            x_in = x_in + self.vis_adapter(
                vis_feat, vis_mask, batch_shape=(B, T), device=feat.device, dtype=x_in.dtype
            )
        h = self.pos_enc(x_in)
        pad_mask = ~valid_mask
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        return self.decode_motion(h, valid_mask)

    def decode_motion(self, h: torch.Tensor, valid_mask: torch.Tensor) -> dict:
        B, T, _ = h.shape
        attn_logits = self.morph_attn(h).squeeze(-1).masked_fill(~valid_mask, -1e4)
        attn_w = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        h_pool = (h * attn_w).sum(dim=1)
        morph = self._raw_morph_to_phys(self.morph_head(h_pool))

        rot_gv_6d = self.rot_head(h)
        R_body_gv = rot6d_to_mat(rot_gv_6d)
        vel_body_xy = self.vel_head(h)
        z_body = F.softplus(self.z_head(h).squeeze(-1)) + 0.05
        dirs = safe_normalize(self.dirs_head(h).view(B, T, 14, 3), dim=-1)
        contact_logits = self.contact_head(h)
        contact_prob = torch.sigmoid(contact_logits)

        root_cam_raw = self.root_cam_head(h)
        root_cam = torch.cat([
            root_cam_raw[..., :2],
            (F.softplus(root_cam_raw[..., 2:3]) + 0.5),
        ], dim=-1)

        pts_body = fk_17pts(morph, dirs)

        out = {
            "morph": morph,
            "rot_gv_6d": rot_gv_6d,
            "R_body_gv": R_body_gv,
            "vel_body_xy": vel_body_xy,
            "z_body": z_body,
            "dirs": dirs,
            "pts_body": pts_body,
            "contact_logits": contact_logits,
            "contact_prob": contact_prob,
            "root_cam": root_cam,
        }
        if self.cam_corr_head is not None:
            pr = self.cam_corr_head(h_pool)
            out["cam_pr_corr"] = torch.stack(
                [
                    torch.tanh(pr[:, 0]) * math.radians(25.0),
                    torch.tanh(pr[:, 1]) * math.radians(12.0),
                ],
                dim=-1,
            )
        return out
