"""Pure-PyTorch ViTPose-H (APT-36K) 17-keypoint quadruped pose estimator.

Reproduces mmpose TopDown ViTPose-Huge (256x192, AP-10K/APT-36K 17 keypoints)
with zero mmcv/mmpose runtime dependencies and batched GPU inference.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

DEFAULT_VITPOSE_CKPT = Path(os.environ.get("PHYSFAUNA_VITPOSE_CKPT", "checkpoints/vitpose-h-apt36k.pth"))

# AP-10K / APT-36K 17-keypoint flip pairs (matches Kirin-17 order verbatim)
FLIP_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1),    # L_Eye <-> R_Eye
    (5, 8),    # L_Shoulder <-> R_Shoulder
    (6, 9),    # L_Elbow <-> R_Elbow
    (7, 10),   # L_F_Paw <-> R_F_Paw
    (11, 14),  # L_Hip <-> R_Hip
    (12, 15),  # L_Knee <-> R_Knee
    (13, 16),  # L_B_Paw <-> R_B_Paw
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class _Block(nn.Module):
    def __init__(self, dim: int = 1280, num_heads: int = 16, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim, dim * mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class _PatchEmbed(nn.Module):
    def __init__(self, embed_dim: int = 1280):
        super().__init__()
        # ratio=1 in ViTPose ViT uses padding = 4 + 2 * (1//2 - 1) = 2 -> (256,192) gives (16,12)=192 tokens
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16, padding=2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        Hp, Wp = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)
        return x, Hp, Wp


class _ViTBackbone(nn.Module):
    def __init__(self, embed_dim: int = 1280, depth: int = 32, num_heads: int = 16):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, 193, embed_dim))
        self.patch_embed = _PatchEmbed(embed_dim=embed_dim)
        self.blocks = nn.ModuleList([_Block(dim=embed_dim, num_heads=num_heads) for _ in range(depth)])
        self.last_norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x, Hp, Wp = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:] + self.pos_embed[:, :1]
        for blk in self.blocks:
            x = blk(x)
        x = self.last_norm(x)
        return x.permute(0, 2, 1).reshape(B, -1, Hp, Wp).contiguous()


class _HeatmapHead(nn.Module):
    def __init__(self, in_channels: int = 1280, out_channels: int = 17):
        super().__init__()
        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.final_layer = nn.Conv2d(256, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.final_layer(self.deconv_layers(x))


class _ViTPoseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _ViTBackbone(embed_dim=1280, depth=32, num_heads=16)
        self.keypoint_head = _HeatmapHead(in_channels=1280, out_channels=17)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.keypoint_head(self.backbone(x))


def _box2cs_xyxy(box_xyxy: np.ndarray, input_w: int = 192, input_h: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = [float(v) for v in box_xyxy[:4]]
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)
    aspect_ratio = input_w / float(input_h)
    center = np.array([x0 + 0.5 * w, y0 + 0.5 * h], dtype=np.float32)
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
    scale = np.array([w / 200.0, h / 200.0], dtype=np.float32) * 1.25
    return center, scale


def _get_3rd_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a - b
    return b + np.array([-d[1], d[0]], dtype=np.float32)


def _get_affine_transform(center: np.ndarray, scale: np.ndarray, dst_w: int = 192, dst_h: int = 256) -> np.ndarray:
    scale_tmp = scale * 200.0
    src_w = float(scale_tmp[0])
    src_dir = np.array([0.0, src_w * -0.5], dtype=np.float32)
    dst_dir = np.array([0.0, dst_w * -0.5], dtype=np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + src_dir
    src[2] = _get_3rd_point(src[0], src[1])

    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0] = [dst_w * 0.5, dst_h * 0.5]
    dst[1] = dst[0] + dst_dir
    dst[2] = _get_3rd_point(dst[0], dst[1])
    return cv2.getAffineTransform(src, dst)


def _decode_heatmaps(heatmaps: np.ndarray, centers: np.ndarray, scales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    N, K, H, W = heatmaps.shape
    flat = heatmaps.reshape(N, K, -1)
    idx = np.argmax(flat, axis=2)
    maxvals = np.take_along_axis(flat, idx[..., None], axis=2)[..., 0].astype(np.float32)

    preds = np.zeros((N, K, 2), dtype=np.float32)
    preds[..., 0] = idx % W
    preds[..., 1] = idx // W
    valid = maxvals > 0.0
    preds[~valid] = 0.0

    # mmpose post_process='default': +/- 0.25 gradient sign refinement
    for n in range(N):
        for k in range(K):
            px = int(preds[n, k, 0])
            py = int(preds[n, k, 1])
            if 1 < px < W - 1 and 1 < py < H - 1:
                hm = heatmaps[n, k]
                dx = hm[py, px + 1] - hm[py, px - 1]
                dy = hm[py + 1, px] - hm[py - 1, px]
                preds[n, k, 0] += float(np.sign(dx)) * 0.25
                preds[n, k, 1] += float(np.sign(dy)) * 0.25

    # transform_preds back to image pixels
    out = np.zeros_like(preds)
    for n in range(N):
        sc = scales[n] * 200.0
        sx = sc[0] / float(W)
        sy = sc[1] / float(H)
        out[n, :, 0] = preds[n, :, 0] * sx + centers[n, 0] - 0.5 * sc[0]
        out[n, :, 1] = preds[n, :, 1] * sy + centers[n, 1] - 0.5 * sc[1]
    return out, maxvals


def _flip_back_heatmaps(hm_flip: np.ndarray) -> np.ndarray:
    out = hm_flip.copy()
    for left, right in FLIP_PAIRS:
        out[:, left] = hm_flip[:, right]
        out[:, right] = hm_flip[:, left]
    out = out[..., ::-1].copy()
    # mmpose shift_heatmap=True
    out[..., 1:] = out[..., :-1]
    return out


class ViTPoseAPT36K:
    """Pure-PyTorch batched ViTPose-H predictor for 17 quadruped landmarks."""

    def __init__(
        self,
        ckpt_path: Path | str = DEFAULT_VITPOSE_CKPT,
        device: torch.device | str = "cuda",
        batch_size: int = 16,
        flip_test: bool = True,
    ):
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.flip_test = bool(flip_test)

        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"ViTPose-H checkpoint not found at {ckpt_path}. "
                "Download 'vitpose-h-apt36k.pth' (ViTAE-Transformer/ViTPose APT-36K) "
                "and pass --vitpose-ckpt or set PHYSFAUNA_VITPOSE_CKPT."
            )
        self.model = _ViTPoseNet()
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device).eval()

        # Warmup once on target device
        if self.device.type == "cuda":
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                _ = self.model(torch.zeros(1, 3, 256, 192, device=self.device))
            torch.cuda.synchronize()

    @torch.no_grad()
    def infer_clip(
        self,
        frames_bgr: Sequence[np.ndarray],
        boxes_xyxy: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched ViTPose-H over frames_bgr[t] cropped by boxes_xyxy[t].

        Returns:
            kps_2d: (T, 17, 2) float32 in pixel coordinates
            kps_score: (T, 17) float32 confidence scores
        """
        T = len(frames_bgr)
        if T == 0:
            return np.zeros((0, 17, 2), dtype=np.float32), np.zeros((0, 17), dtype=np.float32)

        crops = np.empty((T, 3, 256, 192), dtype=np.float32)
        centers = np.empty((T, 2), dtype=np.float32)
        scales = np.empty((T, 2), dtype=np.float32)

        for t in range(T):
            c, s = _box2cs_xyxy(boxes_xyxy[t], 192, 256)
            centers[t] = c
            scales[t] = s
            trans = _get_affine_transform(c, s, 192, 256)
            warped_bgr = cv2.warpAffine(frames_bgr[t], trans, (192, 256), flags=cv2.INTER_LINEAR)
            warped_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            normed = (warped_rgb - IMAGENET_MEAN) / IMAGENET_STD
            crops[t] = np.transpose(normed, (2, 0, 1))

        heatmaps = np.empty((T, 17, 64, 48), dtype=np.float32)
        use_amp = self.device.type == "cuda"
        for i in range(0, T, self.batch_size):
            batch = torch.from_numpy(crops[i : i + self.batch_size]).to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                hm = self.model(batch)
                if self.flip_test:
                    hm_flip = self.model(torch.flip(batch, dims=[3]))
            hm_np = hm.float().cpu().numpy()
            if self.flip_test:
                hm_flip_np = _flip_back_heatmaps(hm_flip.float().cpu().numpy())
                hm_np = 0.5 * (hm_np + hm_flip_np)
            heatmaps[i : i + self.batch_size] = hm_np

        kps_2d, kps_score = _decode_heatmaps(heatmaps, centers, scales)
        return kps_2d.astype(np.float32), kps_score.astype(np.float32)
