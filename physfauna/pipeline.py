"""Standalone pure-PyTorch video -> 3D quadruped motion inference pipeline."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from .kinematics import (
    build_input_features_torch,
    fk_17pts,
    integrate_world_trajectory,
    rectify_camera_R,
    safe_normalize,
    solve_camera_translation,
)
from .klt_camera import R_LEVEL, estimate_raw_klt_camera_R
from .model import QuadrupedReconTransformer

WORK_W = 640
WORK_H = 360
LIMB_BONE_PAIRS = np.array(
    [(5, 6), (6, 7), (8, 9), (9, 10), (11, 12), (12, 13), (14, 15), (15, 16)],
    dtype=int,
)


def compute_bone_cv_pct(pts_world: np.ndarray) -> float:
    """Maximum per-bone length coefficient of variation (%) across frames."""
    vecs = pts_world[:, LIMB_BONE_PAIRS[:, 1]] - pts_world[:, LIMB_BONE_PAIRS[:, 0]]
    lens = np.linalg.norm(vecs, axis=-1)
    means = np.maximum(lens.mean(axis=0), 1e-8)
    cvs = 100.0 * lens.std(axis=0) / means
    return float(np.max(cvs))


@torch.no_grad()
def predict_full_clip(
    model: QuadrupedReconTransformer,
    obs_2d: torch.Tensor,
    obs_gate: torch.Tensor,
    camera_R: torch.Tensor,
    K: torch.Tensor,
    dt: float,
    rate: float = 1.0,
    *,
    use_cam_cues: bool = True,
    apply_cam_corr: bool = True,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Sliding-window (W=64, stride=32, Hann blend) inference returning world-space 3D motion."""
    dev = torch.device(device)
    T = int(obs_2d.shape[0])
    if T < 1:
        raise ValueError("Input sequence must have at least 1 frame.")
    W = 64
    dt_t = torch.tensor([float(dt)], dtype=torch.float32, device=dev)
    rate_t = torch.tensor([float(rate)], dtype=torch.float32, device=dev)

    obs_2d_d = obs_2d.to(dev, dtype=torch.float32)
    obs_gate_d = obs_gate.to(dev, dtype=torch.float32)
    cam_R_d = camera_R.to(dev, dtype=torch.float32)
    K_d = K.to(dev, dtype=torch.float32)

    if T <= W:
        pad = W - T
        o2 = torch.cat([obs_2d_d, torch.zeros(pad, 17, 2, device=dev)], dim=0) if pad else obs_2d_d
        og = torch.cat([obs_gate_d, torch.zeros(pad, 17, device=dev)], dim=0) if pad else obs_gate_d
        cR = (
            torch.cat([cam_R_d, cam_R_d[-1:].repeat(pad, 1, 1)], dim=0)
            if pad
            else cam_R_d
        )
        valid = torch.zeros(1, W, dtype=torch.bool, device=dev)
        valid[0, :T] = True
        feat = build_input_features_torch(
            o2[None], og[None], cR[None], K_d[None], dt_t, rate_t, use_cam_cues=use_cam_cues
        )
        out = model(feat, valid)
        morph = out["morph"]
        R_body_gv = out["R_body_gv"][:, :T]
        vel_body_xy = out["vel_body_xy"][:, :T]
        z_body = out["z_body"][:, :T]
        dirs = out["dirs"][:, :T]
        contact_prob = out["contact_prob"][:, :T]
        cam_pr_corr = out.get("cam_pr_corr")
    else:
        starts = list(range(0, T - W, 32))
        if starts[-1] != T - W:
            starts.append(T - W)

        w_win = torch.hann_window(W + 2, device=dev)[1:-1].clamp(min=0.05)
        R_gv_acc = torch.zeros(T, 3, 3, device=dev)
        vel_acc = torch.zeros(T, 2, device=dev)
        z_acc = torch.zeros(T, device=dev)
        dirs_acc = torch.zeros(T, 14, 3, device=dev)
        cnt_acc = torch.zeros(T, 4, device=dev)
        w_acc = torch.zeros(T, device=dev)

        feats = [
            build_input_features_torch(
                obs_2d_d[s : s + W][None],
                obs_gate_d[s : s + W][None],
                cam_R_d[s : s + W][None],
                K_d[None],
                dt_t,
                rate_t,
                use_cam_cues=use_cam_cues,
            )[0]
            for s in starts
        ]
        batch_f = torch.stack(feats, dim=0)
        out = model(batch_f)
        morph = out["morph"].mean(dim=0, keepdim=True)
        cam_pr_corr = out["cam_pr_corr"].mean(dim=0, keepdim=True) if "cam_pr_corr" in out else None

        for wi, s in enumerate(starts):
            R_gv_acc[s : s + W] += out["R_body_gv"][wi] * w_win.view(W, 1, 1)
            vel_acc[s : s + W] += out["vel_body_xy"][wi] * w_win.view(W, 1)
            z_acc[s : s + W] += out["z_body"][wi] * w_win
            dirs_acc[s : s + W] += out["dirs"][wi] * w_win.view(W, 1, 1)
            cnt_acc[s : s + W] += out["contact_prob"][wi] * w_win.view(W, 1)
            w_acc[s : s + W] += w_win

        R_blend = R_gv_acc / w_acc.view(T, 1, 1)
        U_svd, _, Vh_svd = torch.linalg.svd(R_blend)
        det = torch.det(U_svd @ Vh_svd)
        fix = torch.ones(T, 3, device=dev)
        fix[:, 2] = torch.where(det < 0, -1.0, 1.0)
        R_body_gv = ((U_svd * fix.unsqueeze(1)) @ Vh_svd).unsqueeze(0)

        vel_body_xy = (vel_acc / w_acc.view(T, 1)).unsqueeze(0)
        z_body = (z_acc / w_acc).unsqueeze(0)
        dirs = safe_normalize(dirs_acc / w_acc.view(T, 1, 1), dim=-1).unsqueeze(0)
        contact_prob = (cnt_acc / w_acc.view(T, 1)).unsqueeze(0)

    pts_body = fk_17pts(morph, dirs)
    cam_R_eff = (
        rectify_camera_R(cam_R_d[None], cam_pr_corr)
        if (cam_pr_corr is not None and apply_cam_corr)
        else cam_R_d[None]
    )
    body_w, R_w, pts_w, p_w = integrate_world_trajectory(
        R_body_gv, vel_body_xy, z_body, pts_body, contact_prob, cam_R_eff, dt_t, rate_t
    )
    cam_C_rec, proj_2d = solve_camera_translation(pts_w, cam_R_eff, K_d[None], obs_2d_d[None], obs_gate_d[None])

    res: dict[str, Any] = {
        "morph": morph[0].cpu(),
        "body": body_w[0].cpu(),
        "R_world": R_w[0].cpu(),
        "pts_body": pts_body[0].cpu(),
        "pts_world": pts_w[0].cpu(),
        "p": p_w[0].cpu(),
        "contact_prob": contact_prob[0].cpu(),
        "stance": (contact_prob[0].cpu() > 0.5),
        "projected": proj_2d[0].cpu(),
        "camera_C": cam_C_rec[0].cpu(),
        "camera_R": cam_R_eff[0].cpu(),
    }
    if cam_pr_corr is not None:
        res["cam_pr_corr_deg"] = np.rad2deg(cam_pr_corr[0].cpu().numpy()).astype(np.float32)
    return res


def letterbox_frame(frame_bgr: np.ndarray, target_w: int = WORK_W, target_h: int = WORK_H) -> np.ndarray:
    h0, w0 = frame_bgr.shape[:2]
    if w0 == target_w and h0 == target_h:
        return frame_bgr
    sc = min(target_w / float(w0), target_h / float(h0))
    nw, nh = max(1, int(round(w0 * sc))), max(1, int(round(h0 * sc)))
    resz = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w, 3), dtype=frame_bgr.dtype)
    x0, y0 = (target_w - nw) // 2, (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resz
    return canvas


def decode_video_frames(
    video_path: Path | str,
    *,
    target_fps: float = 10.0,
    target_w: int = WORK_W,
    target_h: int = WORK_H,
    max_frames: int = 0,
) -> Tuple[list[np.ndarray], float]:
    """Decode and resample a video to target_fps with letterbox resize to target_w x target_h."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 1e-3 or src_fps > 240.0:
        src_fps = 30.0
    raw = []
    while True:
        ok, frm = cap.read()
        if not ok:
            break
        raw.append(frm)
    cap.release()
    if not raw:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")

    if target_fps > 0 and src_fps > target_fps * 1.05:
        duration = (len(raw) - 1) / src_fps
        n_out = max(2, int(round(duration * target_fps)) + 1)
        idxs = np.rint(np.linspace(0, len(raw) - 1, n_out)).astype(int)
        dt = float(duration / max(n_out - 1, 1))
    else:
        idxs = np.arange(len(raw), dtype=int)
        dt = float(1.0 / src_fps)

    if max_frames > 0 and len(idxs) > max_frames:
        idxs = idxs[:max_frames]

    frames = [letterbox_frame(raw[int(i)], target_w, target_h) for i in idxs]
    return frames, dt


def make_default_intrinsics(width: int = WORK_W, height: int = WORK_H, focal: Optional[float] = None) -> np.ndarray:
    f = float(focal if focal is not None else width)
    return np.array(
        [[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def keypoints_to_3d(
    model: QuadrupedReconTransformer,
    obs_2d: np.ndarray,
    obs_gate: np.ndarray,
    K: np.ndarray,
    dt: float,
    *,
    rate: float = 1.0,
    camera_R: Optional[np.ndarray] = None,
    frames_bgr: Optional[Sequence[np.ndarray]] = None,
    camera_mode: str = "klt",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Reconstruct world-space 3D motion from 17-point 2D keypoint tracks."""
    obs_2d_np = np.asarray(obs_2d, dtype=np.float32)
    obs_gate_np = np.asarray(obs_gate, dtype=np.float32)
    K_np = np.asarray(K, dtype=np.float32)
    T = obs_2d_np.shape[0]
    timing: dict[str, Any] = {}

    if camera_R is not None:
        cam_R_np = np.asarray(camera_R, dtype=np.float32)
    elif camera_mode == "klt" and frames_bgr is not None:
        idxs = np.rint(np.linspace(0, len(frames_bgr) - 1, T)).astype(int)
        sampled = [frames_bgr[int(i)] for i in idxs]
        t_klt = time.perf_counter()
        cam_R_raw, klt_stats = estimate_raw_klt_camera_R(sampled, obs_2d_np, obs_gate_np, K_np)
        cam_R_np = cam_R_raw.astype(np.float32)
        timing["klt_ms_per_frame"] = round((time.perf_counter() - t_klt) * 1000.0 / max(T, 1), 2)
        timing["klt_stats"] = klt_stats
    else:
        cam_R_np = np.repeat(R_LEVEL[None].astype(np.float32), T, axis=0)

    dev = torch.device(device)
    t_net = time.perf_counter()
    pred = predict_full_clip(
        model,
        torch.from_numpy(obs_2d_np),
        torch.from_numpy(obs_gate_np),
        torch.from_numpy(cam_R_np),
        torch.from_numpy(K_np),
        float(dt),
        float(rate),
        device=dev,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    timing["network_ms_total"] = round((time.perf_counter() - t_net) * 1000.0, 2)

    pts_world = pred["pts_world"].numpy().astype(np.float32)
    projected = pred["projected"].numpy().astype(np.float32)
    valid_2d = obs_gate_np > 0.1
    reproj = np.linalg.norm(projected - obs_2d_np, axis=-1)
    reproj_med = float(np.median(reproj[valid_2d])) if np.any(valid_2d) else float(np.median(reproj))

    return {
        "pts_world": pts_world,
        "body": pred["body"].numpy().astype(np.float32),
        "R_world": pred["R_world"].numpy().astype(np.float32),
        "pts_body": pred["pts_body"].numpy().astype(np.float32),
        "morph": pred["morph"].numpy().astype(np.float32),
        "stance": pred["stance"].numpy().astype(bool),
        "contact_prob": pred["contact_prob"].numpy().astype(np.float32),
        "camera_R": pred["camera_R"].numpy().astype(np.float32),
        "camera_C": pred["camera_C"].numpy().astype(np.float32),
        "projected": projected,
        "obs_2d": obs_2d_np,
        "obs_gate": obs_gate_np,
        "K": K_np,
        "dt": np.float32(dt),
        "rate": np.float32(rate),
        "metrics": {
            "frames": int(T),
            "reproj_px_median": round(reproj_med, 3),
            "bone_cv_pct": round(compute_bone_cv_pct(pts_world), 6),
        },
        "timing": timing,
    }


def video_to_3d(
    video_path: Path | str,
    model: QuadrupedReconTransformer,
    *,
    detector: Any,
    pose_estimator: Any,
    camera_mode: str = "klt",
    focal: Optional[float] = None,
    target_fps: float = 10.0,
    rate: float = 1.0,
    max_frames: int = 0,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run end-to-end RGB video -> detector -> ViTPose-H -> KLT -> 3D motion."""
    frames, dt = decode_video_frames(video_path, target_fps=target_fps, max_frames=max_frames)
    boxes, det_stats = detector.detect_clip(frames)
    t_pose = time.perf_counter()
    obs_2d, obs_gate = pose_estimator.infer_clip(frames, boxes[:, :4])
    pose_ms = (time.perf_counter() - t_pose) * 1000.0 / max(len(frames), 1)
    K = make_default_intrinsics(WORK_W, WORK_H, focal=focal)
    res = keypoints_to_3d(
        model,
        obs_2d,
        obs_gate,
        K,
        dt,
        rate=rate,
        frames_bgr=frames,
        camera_mode=camera_mode,
        device=device,
    )
    res["timing"].update(det_stats)
    res["timing"]["vitpose_ms_per_frame"] = round(pose_ms, 2)
    return res


def save_prediction_npz(out_path: Path | str, result: dict[str, Any]) -> Path:
    """Save prediction dict in the canonical PhysFauna dataset .npz schema."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        k: result[k]
        for k in (
            "pts_world",
            "body",
            "R_world",
            "morph",
            "stance",
            "contact_prob",
            "camera_R",
            "camera_C",
            "K",
            "obs_2d",
            "obs_gate",
            "projected",
            "dt",
            "rate",
        )
        if k in result
    }
    for extra in ("S_clip_m", "L_nom_m"):
        if extra in result:
            arrays[extra] = result[extra]
    np.savez_compressed(out, **arrays)
    return out
