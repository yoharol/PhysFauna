"""Run PhysFauna end-to-end video -> 3D quadruped motion inference (pure PyTorch, zero mmcv).

Supports:
  1) Single RGB video:       --input path/to/clip.mp4 --output outputs/clip.npz
  2) Folder of RGB videos:   --input path/to/videos/  --output outputs/batch/
  3) Pre-extracted 2D tracks: --keypoints-npz tracks.npz --output outputs/clip.npz
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from physfauna.checkpoint import DEFAULT_HF_FILENAME, DEFAULT_HF_REPO, load_model
from physfauna.pipeline import (
    WORK_H,
    WORK_W,
    decode_video_frames,
    keypoints_to_3d,
    make_default_intrinsics,
    save_prediction_npz,
    video_to_3d,
)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

# 17-point skeleton edges: (start_idx, end_idx, BGR color)
# Orange left legs, blue right legs, neutral spine/head
_SKELETON_EDGES = [
    (0, 2, (190, 190, 190)), (1, 2, (190, 190, 190)),
    (0, 3, (190, 190, 190)), (1, 3, (190, 190, 190)),
    (3, 4, (220, 220, 220)),
    (3, 5, (48, 130, 245)), (5, 6, (48, 130, 245)), (6, 7, (48, 130, 245)),      # LF (orange)
    (3, 8, (235, 128, 45)), (8, 9, (235, 128, 45)), (9, 10, (235, 128, 45)),     # RF (blue)
    (4, 11, (48, 130, 245)), (11, 12, (48, 130, 245)), (12, 13, (48, 130, 245)), # LH (orange)
    (4, 14, (235, 128, 45)), (14, 15, (235, 128, 45)), (15, 16, (235, 128, 45)), # RH (blue)
]
_PAW_IDXS = (7, 10, 13, 16)


def _render_preview_mp4(
    frames_bgr: list[np.ndarray],
    result: dict[str, Any],
    out_mp4: Path,
    fps: float = 10.0,
) -> None:
    """Write a lightweight OpenCV side-by-side preview (2D reprojection | side-view 3D skeleton)."""
    T = len(frames_bgr)
    proj = result["projected"]
    obs = result["obs_2d"]
    gate = result["obs_gate"]
    pts_w = result["pts_world"]
    stance = result["stance"]
    h, w = frames_bgr[0].shape[:2]

    # Fixed 3D orthographic side-view viewport across the whole clip
    center_xz = np.median(pts_w[:, :, [0, 2]].reshape(-1, 2), axis=0)
    span = max(float(np.ptp(pts_w[:, :, 0])), float(np.ptp(pts_w[:, :, 2])), 1.5)
    scale = 0.72 * min(w, h) / span

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w * 2, h))
    try:
        for t in range(T):
            left = frames_bgr[t].copy()
            for j in range(17):
                if gate[t, j] > 0.2:
                    cv2.circle(left, (int(round(obs[t, j, 0])), int(round(obs[t, j, 1]))), 3, (255, 220, 0), -1)
            for a, b, col in _SKELETON_EDGES:
                pa = (int(round(proj[t, a, 0])), int(round(proj[t, a, 1])))
                pb = (int(round(proj[t, b, 0])), int(round(proj[t, b, 1])))
                cv2.line(left, pa, pb, col, 2, cv2.LINE_AA)

            right = np.full((h, w, 3), 248, dtype=np.uint8)
            gz = int(round(0.5 * h + (center_xz[1] - 0.0) * scale))
            if 0 <= gz < h:
                cv2.line(right, (20, gz), (w - 20, gz), (190, 195, 205), 2)

            def _proj3d(p: np.ndarray) -> tuple[int, int]:
                u = int(round(0.5 * w + (p[0] - center_xz[0]) * scale))
                v = int(round(0.5 * h - (p[2] - center_xz[1]) * scale))
                return u, v

            for a, b, col in _SKELETON_EDGES:
                cv2.line(right, _proj3d(pts_w[t, a]), _proj3d(pts_w[t, b]), col, 3, cv2.LINE_AA)
            for li, pidx in enumerate(_PAW_IDXS):
                col = (30, 30, 230) if stance[t, li] else (90, 95, 105)
                cv2.circle(right, _proj3d(pts_w[t, pidx]), 6 if stance[t, li] else 4, col, -1)

            cv2.putText(left, f"t={t} | Input 2D (yellow) + Projected 3D", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(right, "Side View 3D (red dot = stance)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 50, 65), 1, cv2.LINE_AA)
            vw.write(np.hstack([left, right]))
    finally:
        vw.release()


def _build_detector(kind: str, device: torch.device):
    from physfauna.detector import CocoFallbackDetector, GroundingDinoAnimalDetector

    if kind == "grounding_dino":
        return GroundingDinoAnimalDetector(device=device)
    return CocoFallbackDetector(device=device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=None, help="Input RGB video file or directory of videos")
    ap.add_argument("--keypoints-npz", type=Path, default=None, help="Optional NPZ with obs_2d (T,17,2) and obs_gate (T,17)")
    ap.add_argument("--output", type=Path, required=True, help="Output .npz file (single clip) or directory (batch)")
    ap.add_argument("--ckpt", type=Path, default=None, help="Local .safetensors or .pt checkpoint")
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO, help="Hugging Face model repo ID to auto-download weights")
    ap.add_argument("--hf-filename", type=str, default=DEFAULT_HF_FILENAME)
    ap.add_argument("--detector", choices=("grounding_dino", "coco"), default="grounding_dino")
    ap.add_argument(
        "--vitpose-ckpt",
        type=Path,
        default=Path(os.environ.get("PHYSFAUNA_VITPOSE_CKPT", "checkpoints/vitpose-h-apt36k.pth")),
        help="Path to vitpose-h-apt36k.pth (for RGB video input)",
    )
    ap.add_argument("--camera-mode", choices=("klt", "level"), default="klt")
    ap.add_argument("--focal", type=float, default=None, help="Focal length in px (defaults to image width = 640)")
    ap.add_argument("--fps", type=float, default=10.0, help="Target resampling FPS (default 10 Hz)")
    ap.add_argument("--rate", type=float, default=1.0, help="Physical seconds per video second (<1 for slow motion)")
    ap.add_argument("--max-frames", type=int, default=0, help="Optional cap on processed frames (0 = all)")
    ap.add_argument("--save-preview", action="store_true", help="Write OpenCV side-by-side preview MP4")
    ap.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    args = ap.parse_args()

    if args.input is None and args.keypoints_npz is None:
        ap.error("Provide --input <video_or_dir> or --keypoints-npz <tracks.npz>.")
    if args.ckpt is None and args.hf_repo is None:
        ap.error("Provide --ckpt <path> or --hf-repo <repo_id>.")

    device = torch.device(args.device)
    model = load_model(args.ckpt, hf_repo=args.hf_repo, filename=args.hf_filename, device=device)

    # Mode 1: Pre-extracted 2D keypoints
    if args.keypoints_npz is not None:
        with np.load(args.keypoints_npz, allow_pickle=False) as d:
            obs_2d = d["obs_2d"].astype(np.float32)
            obs_gate = d["obs_gate"].astype(np.float32) if "obs_gate" in d else np.ones(obs_2d.shape[:2], dtype=np.float32)
            K = d["K"].astype(np.float32) if "K" in d else make_default_intrinsics(WORK_W, WORK_H, focal=args.focal)
            dt = float(d["dt"]) if "dt" in d else float(1.0 / max(args.fps, 1e-3))
            cam_R = d["camera_R"].astype(np.float32) if "camera_R" in d else None
        frames = None
        if args.input is not None and args.input.is_file():
            frames, _ = decode_video_frames(args.input, target_fps=args.fps, max_frames=args.max_frames)
        res = keypoints_to_3d(
            model, obs_2d, obs_gate, K, dt,
            rate=args.rate, camera_R=cam_R, frames_bgr=frames,
            camera_mode=args.camera_mode, device=device,
        )
        out_npz = args.output if args.output.suffix == ".npz" else (args.output / f"{args.keypoints_npz.stem}.npz")
        save_prediction_npz(out_npz, res)
        if args.save_preview and frames is not None:
            _render_preview_mp4(frames[: len(obs_2d)], res, out_npz.with_suffix(".mp4"), fps=1.0 / dt)
        print(json.dumps({"out": str(out_npz), "metrics": res["metrics"], "timing": res["timing"]}, indent=2))
        return

    # Mode 2: Single video or folder of videos
    assert args.input is not None
    if args.input.is_dir():
        videos = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        if not videos:
            raise FileNotFoundError(f"No video files found in {args.input}")
        args.output.mkdir(parents=True, exist_ok=True)
    else:
        videos = [args.input]

    from physfauna.vitpose import ViTPoseAPT36K

    detector = _build_detector(args.detector, device)
    pose_est = ViTPoseAPT36K(ckpt_path=args.vitpose_ckpt, device=device)

    for vp in videos:
        res = video_to_3d(
            vp, model,
            detector=detector, pose_estimator=pose_est,
            camera_mode=args.camera_mode, focal=args.focal,
            target_fps=args.fps, rate=args.rate,
            max_frames=args.max_frames, device=device,
        )
        out_npz = (args.output / f"{vp.stem}.npz") if args.input.is_dir() or args.output.suffix != ".npz" else args.output
        save_prediction_npz(out_npz, res)
        if args.save_preview:
            frames, dt = decode_video_frames(vp, target_fps=args.fps, max_frames=args.max_frames)
            _render_preview_mp4(frames, res, out_npz.with_suffix(".mp4"), fps=1.0 / dt)
        print(json.dumps({"video": vp.name, "out": str(out_npz), "metrics": res["metrics"], "timing": res["timing"]}), flush=True)


if __name__ == "__main__":
    main()
