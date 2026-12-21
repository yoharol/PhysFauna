"""Differentiable quadruped kinematics, Gravity-View transforms, and camera/world utilities."""
from typing import Tuple
import numpy as np
import torch
import torch.nn.functional as F

# Exact Kirin 17-point <-> 34-joint correspondence
# Kirin-17: 0=L_eye, 1=R_eye, 2=nose, 3=withers, 4=pelvis,
#           5..7=LF(elbow,wrist,paw), 8..10=RF, 11..13=LH, 14..16=RH
IDX17_FROM_34_BODY = [31, 14, 24, 7, 8, 9, 11, 12, 13, 17, 18, 19, 21, 22, 23]  # -> pts[2:17]
ANCHOR_IDXS_34 = (6, 10, 16, 20)  # LF, RF, LH, RH hip/shoulder anchors
HEAD_IDX_34 = 15
WITHERS_IDX_34 = 14
PELVIS_IDX_34 = 24
NOSE_IDX_34 = 31

PAW_INDICES_17 = (7, 10, 13, 16)
LEFT_RIGHT_SWAP_17 = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13]
LEFT_RIGHT_SWAP_4 = [1, 0, 3, 2]
LEFT_RIGHT_SWAP_DIRS = [
    3, 4, 5,     # LF <- RF
    0, 1, 2,     # RF <- LF
    9, 10, 11,   # LH <- RH
    6, 7, 8,     # RH <- LH
    12, 13,      # neck, snout
]

BONE_EDGES_17 = (
    (3, 4), (2, 3), (0, 2), (1, 2),
    (5, 6), (6, 7), (8, 9), (9, 10),
    (11, 12), (12, 13), (14, 15), (15, 16),
)


def safe_normalize(v: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return v / torch.linalg.norm(v, dim=dim, keepdim=True).clamp(min=eps)


def safe_normalize_np(v: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, eps)


def rot6d_to_mat(r6d: torch.Tensor) -> torch.Tensor:
    """Convert (..., 6) 6D rotation [col0, col1] to orthonormal (..., 3, 3) matrix."""
    c0 = safe_normalize(r6d[..., 0:3], dim=-1)
    b1 = r6d[..., 3:6]
    c1 = b1 - (c0 * b1).sum(dim=-1, keepdim=True) * c0
    c1 = safe_normalize(c1, dim=-1)
    c2 = torch.cross(c0, c1, dim=-1)
    return torch.stack([c0, c1, c2], dim=-1)


def mat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def so3_log_np(R: np.ndarray) -> np.ndarray:
    """Axis-angle vector (..., 3) from rotation matrix (..., 3, 3)."""
    tr = np.trace(R, axis1=-2, axis2=-1)
    cos_t = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    theta = np.arccos(cos_t)
    skew = np.stack(
        [R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]],
        axis=-1,
    )
    small = theta < 1e-4
    scale = np.where(small, 0.5, theta / (2.0 * np.maximum(np.sin(theta), 1e-8)))
    return scale[..., None] * skew


def compute_gv_frames_np(camera_R: np.ndarray) -> np.ndarray:
    """Gravity-View frames R_gv (T, 3, 3): rows = [right_x, cam_fwd_horiz_y, world_up_z]."""
    fwd = camera_R[:, 2, :].copy()
    fwd[:, 2] = 0.0
    n = np.linalg.norm(fwd, axis=-1, keepdims=True)
    bad = n[:, 0] < 1e-6
    if np.any(bad):
        fwd[bad] = np.array([0.0, 1.0, 0.0])
        n[bad] = 1.0
    gv_y = fwd / n
    gv_z = np.broadcast_to(np.array([0.0, 0.0, 1.0]), gv_y.shape).copy()
    gv_x = np.cross(gv_y, gv_z)
    gv_x = safe_normalize_np(gv_x, axis=-1)
    return np.stack([gv_x, gv_y, gv_z], axis=-2).astype(np.float32)  # world -> GV_t


def compute_gv_frames_torch(camera_R: torch.Tensor) -> torch.Tensor:
    """Torch version of Gravity-View frame R_gv (..., 3, 3): world -> GV_t."""
    fwd = camera_R[..., 2, :].clone()
    fwd[..., 2] = 0.0
    n = torch.linalg.norm(fwd, dim=-1, keepdim=True)
    fallback = torch.zeros_like(fwd)
    fallback[..., 1] = 1.0
    fwd = torch.where(n < 1e-6, fallback, fwd)
    gv_y = safe_normalize(fwd, dim=-1)
    gv_z = torch.zeros_like(gv_y)
    gv_z[..., 2] = 1.0
    gv_x = safe_normalize(torch.cross(gv_y, gv_z, dim=-1), dim=-1)
    return torch.stack([gv_x, gv_y, gv_z], dim=-2)


def rectify_camera_R(camera_R: torch.Tensor, cam_pr_corr: torch.Tensor) -> torch.Tensor:
    """
    Apply clip-level pitch/roll rectification in frame-0 Gravity-View space to world-to-camera R.
    camera_R: (B, T, 3, 3), cam_pr_corr: (B, 2) = [delta_pitch_rad, delta_roll_rad].
    """
    cR = camera_R.float()
    pr = cam_pr_corr.float()
    R_gv0 = compute_gv_frames_torch(cR[:, 0])  # (B, 3, 3)

    pitch = pr[:, 0]
    roll = pr[:, 1]
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cr, sr = torch.cos(roll), torch.sin(roll)
    zeros = torch.zeros_like(pitch)
    ones = torch.ones_like(pitch)

    Rx = torch.stack(
        [
            torch.stack([ones, zeros, zeros], dim=-1),
            torch.stack([zeros, cp, -sp], dim=-1),
            torch.stack([zeros, sp, cp], dim=-1),
        ],
        dim=-2,
    )
    Ry = torch.stack(
        [
            torch.stack([cr, zeros, sr], dim=-1),
            torch.stack([zeros, ones, zeros], dim=-1),
            torch.stack([-sr, zeros, cr], dim=-1),
        ],
        dim=-2,
    )
    R_corr_gv = torch.bmm(Ry, Rx)
    G_corr = torch.bmm(R_gv0.transpose(-1, -2), torch.bmm(R_corr_gv, R_gv0))
    return torch.einsum("btij,bjk->btik", cR, G_corr).to(dtype=camera_R.dtype)


def _head_basis_torch(dir_neck: torch.Tensor, dir_snout: torch.Tensor) -> torch.Tensor:
    """Right-handed head frame from unit neck (...,3) & snout (...,3) in body coords."""
    x_h = safe_normalize(dir_snout, dim=-1)
    up_b = torch.zeros_like(x_h)
    up_b[..., 2] = 1.0
    y_h = torch.cross(up_b, x_h, dim=-1)
    # Fallback when snout points nearly vertically
    alt = torch.cross(safe_normalize(dir_neck, dim=-1), x_h, dim=-1)
    use_alt = torch.linalg.norm(y_h, dim=-1, keepdim=True) < 1e-3
    y_h = torch.where(use_alt, alt, y_h)
    y_h = safe_normalize(y_h, dim=-1)
    z_h = safe_normalize(torch.cross(x_h, y_h, dim=-1), dim=-1)
    return torch.stack([x_h, y_h, z_h], dim=-1)  # columns = head axes in body frame


def unpack_morphology_and_dirs_np(
    joints_34: np.ndarray,
    pts_17: np.ndarray,
    R_body: np.ndarray,
    body_pos: np.ndarray,
    S_clip: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract clip-constant morph(23,) and per-frame unit dirs(T,14,3) in S_clip-normalized body coords."""
    # World -> body coords normalized by S_clip
    j_body = np.einsum("tji,tnj->tni", R_body, joints_34 - body_pos[:, None, :]) / S_clip
    p_body = np.einsum("tji,tnj->tni", R_body, pts_17 - body_pos[:, None, :]) / S_clip

    withers_loc = np.median(j_body[:, WITHERS_IDX_34], axis=0)
    pelvis_loc = np.median(j_body[:, PELVIS_IDX_34], axis=0)
    a_lf = np.median(j_body[:, ANCHOR_IDXS_34[0]], axis=0)
    a_rf = np.median(j_body[:, ANCHOR_IDXS_34[1]], axis=0)
    a_lh = np.median(j_body[:, ANCHOR_IDXS_34[2]], axis=0)
    a_rh = np.median(j_body[:, ANCHOR_IDXS_34[3]], axis=0)
    front_anchor = np.array([0.5 * (a_lf[0] + a_rf[0]), 0.5 * (a_lf[1] - a_rf[1]), 0.5 * (a_lf[2] + a_rf[2])])
    hind_anchor = np.array([0.5 * (a_lh[0] + a_rh[0]), 0.5 * (a_lh[1] - a_rh[1]), 0.5 * (a_lh[2] + a_rh[2])])

    # Chains: [anchor -> pt_a -> pt_b -> pt_c]
    chains = [
        (ANCHOR_IDXS_34[0], (7, 8, 9)),     # LF
        (ANCHOR_IDXS_34[1], (11, 12, 13)),  # RF
        (ANCHOR_IDXS_34[2], (17, 18, 19)),  # LH
        (ANCHOR_IDXS_34[3], (21, 22, 23)),  # RH
    ]
    dirs = np.zeros((len(j_body), 14, 3), dtype=np.float32)
    seg_lens = np.zeros((4, 3), dtype=np.float64)
    for leg_i, (a_idx, (j0, j1, j2)) in enumerate(chains):
        v0 = j_body[:, j0] - j_body[:, a_idx]
        v1 = j_body[:, j1] - j_body[:, j0]
        v2 = j_body[:, j2] - j_body[:, j1]
        for s_i, vv in enumerate((v0, v1, v2)):
            ln = np.linalg.norm(vv, axis=-1, keepdims=True)
            seg_lens[leg_i, s_i] = float(np.median(ln))
            dirs[:, leg_i * 3 + s_i] = vv / np.maximum(ln, 1e-8)

    l_fore = 0.5 * (seg_lens[0] + seg_lens[1])
    l_hind = 0.5 * (seg_lens[2] + seg_lens[3])

    v_neck = j_body[:, HEAD_IDX_34] - j_body[:, WITHERS_IDX_34]
    ln_neck = np.linalg.norm(v_neck, axis=-1, keepdims=True)
    l_neck = float(np.median(ln_neck))
    dirs[:, 12] = v_neck / np.maximum(ln_neck, 1e-8)

    v_snout = j_body[:, NOSE_IDX_34] - j_body[:, HEAD_IDX_34]
    ln_snout = np.linalg.norm(v_snout, axis=-1, keepdims=True)
    l_snout = float(np.median(ln_snout))
    dirs[:, 13] = v_snout / np.maximum(ln_snout, 1e-8)

    # Head-frame symmetric eye offset relative to head (15)
    with torch.no_grad():
        hb = _head_basis_torch(torch.from_numpy(dirs[:, 12]), torch.from_numpy(dirs[:, 13])).numpy()
    e_l_head = np.einsum("tji,tj->ti", hb, p_body[:, 0] - j_body[:, HEAD_IDX_34])
    e_r_head = np.einsum("tji,tj->ti", hb, p_body[:, 1] - j_body[:, HEAD_IDX_34])
    eye_off = np.array([
        float(np.median(0.5 * (e_l_head[:, 0] + e_r_head[:, 0]))),
        float(np.median(0.5 * (e_l_head[:, 1] - e_r_head[:, 1]))),
        float(np.median(0.5 * (e_l_head[:, 2] + e_r_head[:, 2]))),
    ])

    morph = np.concatenate([
        withers_loc,
        pelvis_loc,
        front_anchor,
        hind_anchor,
        l_fore,
        l_hind,
        [l_neck, l_snout],
        eye_off,
    ]).astype(np.float32)
    return morph, dirs


def fk_17pts(morph: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """
    Differentiable exact constant-bone-length forward kinematics in body frame.
    morph: (B, 23) = [withers(3), pelvis(3), front_a(3), hind_a(3), l_fore(3), l_hind(3), l_neck(1), l_snout(1), eye_off(3)]
    dirs:  (B, T, 14, 3) unit bone directions
    returns pts_body: (B, T, 17, 3) normalized by S_clip
    """
    B, T, _, _ = dirs.shape
    u = safe_normalize(dirs, dim=-1)

    withers = morph[:, 0:3].unsqueeze(1).expand(B, T, 3)
    pelvis = morph[:, 3:6].unsqueeze(1).expand(B, T, 3)
    fa = morph[:, 6:9]
    ha = morph[:, 9:12]
    a_lf = fa.unsqueeze(1).expand(B, T, 3)
    a_rf = torch.stack([fa[:, 0], -fa[:, 1], fa[:, 2]], dim=-1).unsqueeze(1).expand(B, T, 3)
    a_lh = ha.unsqueeze(1).expand(B, T, 3)
    a_rh = torch.stack([ha[:, 0], -ha[:, 1], ha[:, 2]], dim=-1).unsqueeze(1).expand(B, T, 3)

    l_fore = morph[:, 12:15].view(B, 1, 3, 1).clamp(min=1e-4)
    l_hind = morph[:, 15:18].view(B, 1, 3, 1).clamp(min=1e-4)
    l_neck = morph[:, 18:19].view(B, 1, 1).clamp(min=1e-4)
    l_snout = morph[:, 19:20].view(B, 1, 1).clamp(min=1e-4)
    eye_off = morph[:, 20:23]

    def leg_chain(anchor, u_leg, lens):
        j0 = anchor + u_leg[..., 0, :] * lens[..., 0, :]
        j1 = j0 + u_leg[..., 1, :] * lens[..., 1, :]
        j2 = j1 + u_leg[..., 2, :] * lens[..., 2, :]
        return j0, j1, j2

    lf0, lf1, lf2 = leg_chain(a_lf, u[:, :, 0:3], l_fore)
    rf0, rf1, rf2 = leg_chain(a_rf, u[:, :, 3:6], l_fore)
    lh0, lh1, lh2 = leg_chain(a_lh, u[:, :, 6:9], l_hind)
    rh0, rh1, rh2 = leg_chain(a_rh, u[:, :, 9:12], l_hind)

    head = withers + u[:, :, 12] * l_neck
    nose = head + u[:, :, 13] * l_snout

    hb = _head_basis_torch(u[:, :, 12], u[:, :, 13])  # (B, T, 3, 3)
    e_l_loc = torch.stack([eye_off[:, 0], eye_off[:, 1], eye_off[:, 2]], dim=-1).view(B, 1, 3)
    e_r_loc = torch.stack([eye_off[:, 0], -eye_off[:, 1], eye_off[:, 2]], dim=-1).view(B, 1, 3)
    eye_l = head + torch.einsum("btij,btj->bti", hb, e_l_loc.expand(B, T, 3))
    eye_r = head + torch.einsum("btij,btj->bti", hb, e_r_loc.expand(B, T, 3))

    return torch.stack(
        [eye_l, eye_r, nose, withers, pelvis, lf0, lf1, lf2, rf0, rf1, rf2, lh0, lh1, lh2, rh0, rh1, rh2],
        dim=2,
    )


def build_input_features_torch(
    obs_2d: torch.Tensor,
    obs_gate: torch.Tensor,
    camera_R: torch.Tensor,
    K: torch.Tensor,
    dt: torch.Tensor,
    rate: torch.Tensor,
    use_cam_cues: bool = True,
) -> torch.Tensor:
    """
    Build normalized per-frame input tensor (B, T, 133).
    obs_2d: (B, T, 17, 2), obs_gate: (B, T, 17), camera_R: (B, T, 3, 3),
    K: (B, 3, 3), dt: (B,) physical frame step in seconds (e.g. 0.1 at 10Hz, 0.0333 at 30Hz),
    rate: (B,) physical_to_video_rate (1.0 for normal speed, 0.5 for 2x slow-mo; NOT sampling FPS!).
    """
    B, T, _, _ = obs_2d.shape
    fx = K[:, 0, 0].view(B, 1, 1).clamp(min=1.0)
    fy = K[:, 1, 1].view(B, 1, 1).clamp(min=1.0)
    cx = K[:, 0, 2].view(B, 1, 1)
    cy = K[:, 1, 2].view(B, 1, 1)

    rays_u = (obs_2d[..., 0] - cx) / fx
    rays_v = (obs_2d[..., 1] - cy) / fy
    rays = torch.stack([rays_u, rays_v], dim=-1).clamp(-3.0, 3.0)  # (B, T, 17, 2)

    w = obs_gate.clamp(min=0.0, max=1.0)  # (B, T, 17)
    w_sum = w.sum(dim=-1, keepdim=True).clamp(min=1e-4)  # (B, T, 1)
    # Fallback uniform weights when all joints gated out
    no_vis = (w.sum(dim=-1, keepdim=True) < 1e-3)
    w_eff = torch.where(no_vis, torch.ones_like(w) / 17.0, w / w_sum)

    center = (rays * w_eff.unsqueeze(-1)).sum(dim=2, keepdim=True)  # (B, T, 1, 2)
    diff_c = rays - center
    var = ((diff_c ** 2) * w_eff.unsqueeze(-1)).sum(dim=2).clamp(min=1e-6)  # (B, T, 2)
    rms_scale = torch.sqrt(var.sum(dim=-1, keepdim=True)).clamp(min=0.02, max=2.0)  # (B, T, 1)

    norm_2d = (diff_c / rms_scale.unsqueeze(-1)).clamp(-4.0, 4.0)  # (B, T, 17, 2)

    vel_rays = torch.zeros_like(rays)
    if T > 1:
        dt_safe = dt.view(B, 1, 1, 1).clamp(min=1e-3)
        vel_rays[:, 1:] = ((rays[:, 1:] - rays[:, :-1]) / dt_safe).clamp(-5.0, 5.0)
        vel_rays[:, 0] = vel_rays[:, 1]

    # Box stats (B, T, 4): center_uv (2), log_scale (1), mean_gate (1)
    box_feat = torch.cat([
        center.squeeze(2),
        torch.log(rms_scale),
        w.mean(dim=-1, keepdim=True),
    ], dim=-1)  # (B, T, 4)

    if use_cam_cues:
        up_w = torch.zeros(B, T, 3, device=obs_2d.device, dtype=obs_2d.dtype)
        up_w[..., 2] = 1.0
        g_cam = torch.einsum("btij,btj->bti", camera_R, up_w)  # (B, T, 3)

        omega_cam = torch.zeros(B, T, 3, device=obs_2d.device, dtype=obs_2d.dtype)
        if T > 1:
            dR = torch.einsum("btik,btjk->btij", camera_R[:, 1:], camera_R[:, :-1])  # R_t @ R_{t-1}^T
            skew = torch.stack([
                dR[..., 2, 1] - dR[..., 1, 2],
                dR[..., 0, 2] - dR[..., 2, 0],
                dR[..., 1, 0] - dR[..., 0, 1],
            ], dim=-1)
            dt_cam = dt.view(B, 1, 1).clamp(min=1e-3)
            omega_cam[:, 1:] = (0.5 * skew / dt_cam).clamp(-6.0, 6.0)
            omega_cam[:, 0] = omega_cam[:, 1]

        # Yaw change in world horizontal plane
        fwd_w = camera_R[..., 2, :2]
        fwd_w = fwd_w / torch.linalg.norm(fwd_w, dim=-1, keepdim=True).clamp(min=1e-5)
        d_yaw = torch.zeros(B, T, device=obs_2d.device, dtype=obs_2d.dtype)
        if T > 1:
            cross_z = fwd_w[:, :-1, 0] * fwd_w[:, 1:, 1] - fwd_w[:, :-1, 1] * fwd_w[:, 1:, 0]
            dot_z = (fwd_w[:, :-1] * fwd_w[:, 1:]).sum(dim=-1)
            d_yaw[:, 1:] = torch.atan2(cross_z, dot_z)
            d_yaw[:, 0] = d_yaw[:, 1]
        cam_scalar = torch.stack([
            torch.cos(d_yaw),
            torch.sin(d_yaw),
            torch.log(fx.squeeze(-1) / 640.0).expand(B, T),
            torch.log(rate.view(B, 1).clamp(min=0.1)).expand(B, T),
        ], dim=-1)  # (B, T, 4)
        cam_feats = torch.cat([g_cam, omega_cam, cam_scalar], dim=-1)  # (B, T, 10)
    else:
        cam_feats = torch.zeros(B, T, 10, device=obs_2d.device, dtype=obs_2d.dtype)

    feat = torch.cat([
        norm_2d.reshape(B, T, 34),
        rays.reshape(B, T, 34),
        vel_rays.reshape(B, T, 34),
        w,              # 17
        box_feat,       # 4
        cam_feats,      # 10
    ], dim=-1)          # total = 34+34+34+17+4+10 = 133
    return torch.nan_to_num(feat, nan=0.0, posinf=4.0, neginf=-4.0)


def integrate_world_trajectory(
    R_body_gv: torch.Tensor,
    vel_body_xy: torch.Tensor,
    z_body: torch.Tensor,
    pts_body: torch.Tensor,
    contact_prob: torch.Tensor,
    camera_R: torch.Tensor,
    dt: torch.Tensor,
    rate: torch.Tensor,
    slip_blend: float = 0.65,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Integrate Gravity-View predictions into full world trajectory with stance zero-slip fusion.
    Returns: body_world (B, T, 3), R_world (B, T, 3, 3), pts_world (B, T, 17, 3), p_world (B, T, 4, 3).
    """
    B, T = z_body.shape
    R_gv = compute_gv_frames_torch(camera_R)  # world -> GV
    R_world = torch.einsum("btji,btjk->btik", R_gv, R_body_gv)  # body -> world

    pts_rel_world = torch.einsum("btij,btnj->btni", R_world, pts_body)
    paws_rel_world = pts_rel_world[:, :, list(PAW_INDICES_17), :]  # (B, T, 4, 3)

    # Rotate body-local horizontal velocity (v_bx, v_by, 0) into world frame
    v_b3 = torch.zeros(B, T, 3, device=z_body.device, dtype=z_body.dtype)
    v_b3[..., :2] = vel_body_xy
    v_w = torch.einsum("btij,btj->bti", R_world, v_b3)  # (B, T, 3)

    step_dt = (dt / rate.clamp(min=0.1)).view(B, 1, 1)
    xy = torch.zeros(B, T, 2, device=z_body.device, dtype=z_body.dtype)
    if T > 1:
        vel_disp = 0.5 * (v_w[:, :-1, :2] + v_w[:, 1:, :2]) * step_dt  # (B, T-1, 2)
        c_pair = torch.minimum(contact_prob[:, :-1], contact_prob[:, 1:])  # (B, T-1, 4)
        c_mask = (c_pair > 0.45).float() * c_pair
        c_sum = c_mask.sum(dim=-1, keepdim=True)  # (B, T-1, 1)
        paw_delta = -(paws_rel_world[:, 1:, :, :2] - paws_rel_world[:, :-1, :, :2])  # (B, T-1, 4, 2)
        kin_disp = (paw_delta * c_mask.unsqueeze(-1)).sum(dim=2) / c_sum.clamp(min=1e-4)
        alpha = torch.where(c_sum > 0.2, torch.full_like(c_sum, slip_blend), torch.zeros_like(c_sum))
        disp = (1.0 - alpha) * vel_disp + alpha * kin_disp
        xy[:, 1:] = torch.cumsum(disp, dim=1)

    body_world = torch.cat([xy, z_body.unsqueeze(-1)], dim=-1)
    pts_world = pts_rel_world + body_world.unsqueeze(2)
    p_world = pts_world[:, :, list(PAW_INDICES_17), :]
    return body_world, R_world, pts_world, p_world


def solve_camera_translation(
    pts_world: torch.Tensor,
    camera_R: torch.Tensor,
    K: torch.Tensor,
    obs_2d: torch.Tensor,
    obs_gate: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Closed-form LLS recovery of per-frame camera_C[t] (normalized S_clip units) aligning
    pts_world to 2D observations under known camera_R and K.
    Returns camera_C (B, T, 3), projected_2d (B, T, 17, 2).
    """
    B, T, N, _ = pts_world.shape
    fx = K[:, 0, 0].view(B, 1, 1).clamp(min=1.0)
    fy = K[:, 1, 1].view(B, 1, 1).clamp(min=1.0)
    cx = K[:, 0, 2].view(B, 1, 1)
    cy = K[:, 1, 2].view(B, 1, 1)

    u_ray = (obs_2d[..., 0] - cx) / fx  # (B, T, 17)
    v_ray = (obs_2d[..., 1] - cy) / fy  # (B, T, 17)

    # q = pts_world @ R_c^T ; x_cam = q + t_c where t_c = -R_c @ C_c
    q = torch.einsum("btik,btnk->btni", camera_R, pts_world)
    qx, qy, qz = q[..., 0], q[..., 1], q[..., 2]

    w = obs_gate.clamp(min=0.05)  # small baseline weight so blind frames stay well-conditioned
    sqrt_w = torch.sqrt(w)

    # Linear system A t_c = b per (B, T):
    # row1: t_x - u_ray * t_z = u_ray * qz - qx
    # row2: t_y - v_ray * t_z = v_ray * qz - qy
    zeros = torch.zeros_like(u_ray)
    ones = torch.ones_like(u_ray)
    A1 = torch.stack([ones, zeros, -u_ray], dim=-1) * sqrt_w.unsqueeze(-1)
    A2 = torch.stack([zeros, ones, -v_ray], dim=-1) * sqrt_w.unsqueeze(-1)
    b1 = (u_ray * qz - qx) * sqrt_w
    b2 = (v_ray * qz - qy) * sqrt_w

    A = torch.cat([A1, A2], dim=2)  # (B, T, 34, 3)
    b = torch.cat([b1, b2], dim=2).unsqueeze(-1)  # (B, T, 34, 1)

    AtA = torch.einsum("btni,btnj->btij", A, A) + 1e-4 * torch.eye(3, device=pts_world.device)
    Atb = torch.einsum("btni,btnk->btik", A, b)
    t_c = torch.linalg.solve(AtA.float(), Atb.float()).squeeze(-1).to(pts_world.dtype)  # (B, T, 3)

    x_cam = q + t_c.unsqueeze(2)
    z_safe = x_cam[..., 2].clamp(min=0.1)
    proj_u = fx * (x_cam[..., 0] / z_safe) + cx
    proj_v = fy * (x_cam[..., 1] / z_safe) + cy
    projected = torch.stack([proj_u, proj_v], dim=-1)

    camera_C = -torch.einsum("btji,btj->bti", camera_R, t_c)
    return camera_C, projected
