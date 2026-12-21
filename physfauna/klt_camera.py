"""Online CPU KLT background tracking + RANSAC essential / PnP camera rotation estimator.

Zero offline Bundle Adjustment and zero animal velocity priors:
- Masks out the detected quadruped bounding box (obs_2d +/- 15 px).
- Tracks bidirectional Lucas-Kanade background points (forward-backward error < 1 px).
- Estimates per-frame relative rotation dR from RANSAC Essential Matrix (+ PnP refinement)
  anchored at frame 0 to an upright gravity-level gauge R_level (world +Z up, camera +Y fwd).
"""
from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np

R_LEVEL = np.array(
    [
        [1.0, 0.0, 0.0],   # camera right = world +X
        [0.0, 0.0, -1.0],  # camera down  = world -Z
        [0.0, 1.0, 0.0],   # camera fwd   = world +Y
    ],
    dtype=np.float64,
)


def _rotation_geodesic_deg(R_rel: np.ndarray) -> float:
    tr = float(np.trace(R_rel))
    return float(np.rad2deg(np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))))


def _project_orthonormal(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def _extract_klt_background_tracks(
    frames_bgr: list[np.ndarray],
    obs_2d: np.ndarray,
    obs_gate: np.ndarray,
    width: int = 640,
    height: int = 360,
    slots_each: int = 80,
) -> dict:
    """Bidirectional KLT feature tracking strictly outside the animal bbox."""
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    tracks: list[list[tuple[int, list[float]]]] = []
    near_ground: list[bool] = []
    ids = np.empty(0, dtype=int)
    points: Optional[np.ndarray] = None
    previous: Optional[np.ndarray] = None
    feet = np.array([7, 10, 13, 16])
    lk = dict(winSize=(21, 21), maxLevel=3)

    T = len(frames_bgr)
    for k in range(T):
        frame = frames_bgr[k]
        if (frame.shape[1], frame.shape[0]) != (width, height):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = np.full((height, width), 255, dtype=np.uint8)

        visible = np.asarray(obs_gate[k], dtype=float) > 0.3
        xy = np.asarray(obs_2d[k], dtype=float)
        detected = xy[visible]
        if len(detected):
            tl = tuple(np.clip(np.floor(detected.min(0) - 18).astype(int), [0, 0], [width - 1, height - 1]))
            br = tuple(np.clip(np.ceil(detected.max(0) + 18).astype(int), [0, 0], [width - 1, height - 1]))
            cv2.rectangle(mask, tl, br, 0, -1)

        seen_feet = feet[visible[feet]]
        level = float(xy[seen_feet, 1].max() + 10) if len(seen_feet) else float(height)
        ground = mask.copy()
        ground[: int(np.clip(np.ceil(level), 0, height))] = 0

        if previous is not None and len(ids):
            nxt, f_ok, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, **lk)
            back, b_ok, _ = cv2.calcOpticalFlowPyrLK(gray, previous, nxt, None, **lk)
            x, y = np.rint(nxt[:, 0]).astype(int).T
            keep = (f_ok[:, 0] > 0) & (b_ok[:, 0] > 0)
            keep &= np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1.0
            keep &= (x >= 0) & (x < width) & (y >= 0) & (y < height)
            keep &= mask[y.clip(0, height - 1), x.clip(0, width - 1)] > 0
            ids, points = ids[keep], nxt[keep]
            for tid, pos in zip(ids, points[:, 0]):
                tracks[tid].append((k, [float(pos[0]), float(pos[1])]))

        if k % 5 == 0:
            for is_ground in (True, False):
                free = ground.copy() if is_ground else mask.copy()
                if not is_ground:
                    free[ground > 0] = 0
                if points is not None:
                    for px, py in points[:, 0]:
                        cv2.circle(free, (round(float(px)), round(float(py))), 8, 0, -1)
                active_cnt = sum(1 for i in ids if near_ground[i] == is_ground)
                slots = max(0, slots_each - active_cnt)
                new = cv2.goodFeaturesToTrack(gray, slots, 0.003, 8, mask=free) if slots > 0 else None
                if new is not None:
                    new_ids = np.arange(len(tracks), len(tracks) + len(new))
                    ids = np.r_[ids, new_ids]
                    points = new if points is None or len(points) == 0 else np.concatenate((points, new), axis=0)
                    for pos in new[:, 0]:
                        tracks.append([(k, [float(pos[0]), float(pos[1])])])
                        near_ground.append(is_ground)
        previous = gray

    kept = [(t, g) for t, g in zip(tracks, near_ground) if len(t) >= 3]
    if not kept:
        return dict(
            frame=np.empty(0, dtype=int),
            point=np.empty(0, dtype=int),
            xy=np.empty((0, 2), dtype=np.float64),
            ground=np.empty(0, dtype=bool),
        )
    return dict(
        frame=np.array([f for t, _ in kept for f, _ in t], dtype=int),
        point=np.array([i for i, (t, _) in enumerate(kept) for _ in t], dtype=int),
        xy=np.array([xy for t, _ in kept for _, xy in t], dtype=np.float64).reshape(-1, 2),
        ground=np.array([g for _, g in kept], dtype=bool),
    )


def estimate_raw_klt_camera_R(
    frames_bgr: list[np.ndarray],
    obs_2d: np.ndarray,
    obs_gate: np.ndarray,
    K: np.ndarray,
    *,
    R0_init: Optional[np.ndarray] = None,
    L_nom: float = 1.0,
) -> Tuple[np.ndarray, dict]:
    """
    Estimate sequential camera_R[t] (T, 3, 3) (world-to-camera) using ONLY
    CPU KLT background tracking + RANSAC Essential-matrix / Homography-free PnP.
    Zero offline BA and zero animal velocity.
    """
    t0 = time.perf_counter()
    T = len(frames_bgr)
    K64 = np.asarray(K, dtype=np.float64)
    invK = np.linalg.inv(K64)
    R0 = R_LEVEL.copy() if R0_init is None else _project_orthonormal(np.asarray(R0_init, dtype=np.float64))

    tr = _extract_klt_background_tracks(frames_bgr, obs_2d, obs_gate)
    fi, pi, uv, gnd = tr["frame"], tr["point"], tr["xy"], tr["ground"]

    R_seq = np.zeros((T, 3, 3), dtype=np.float64)
    C_seq = np.zeros((T, 3), dtype=np.float64)
    R_seq[0] = R0
    C_seq[0] = np.array([0.0, -5.0 * L_nom, 1.2 * L_nom], dtype=np.float64)

    # Register initial ground points on Z=0 for PnP backup, plus sequential Essential/RANSAC
    n_tracks = int(pi.max() + 1) if len(pi) else 0
    world = np.full((n_tracks, 3), np.nan, dtype=np.float64)

    def _register_ground(k_idx: int):
        if len(fi) == 0:
            return
        ids = np.flatnonzero(fi == k_idx)
        pids = pi[ids]
        pts = uv[ids]
        new = gnd[pids] & (~np.isfinite(world[pids]).all(axis=1))
        if not np.any(new):
            return
        rays = np.c_[pts[new], np.ones(int(new.sum()))] @ invK.T
        wr = rays @ R_seq[k_idx]
        ok = wr[:, 2] < -0.03
        if np.any(ok):
            d = -C_seq[k_idx, 2] / wr[ok, 2]
            ok2 = (d > 0.2 * L_nom) & (d < 80.0 * L_nom)
            if np.any(ok2):
                world[pids[new][ok][ok2]] = C_seq[k_idx] + wr[ok][ok2] * d[ok2, None]

    _register_ground(0)
    per_frame_method = ["init"]
    max_step_deg = 12.0

    for k in range(1, T):
        R_seq[k] = R_seq[k - 1]
        C_seq[k] = C_seq[k - 1]
        method_k = "hold"

        if len(fi) > 0:
            # 1) Try sequential RANSAC Essential / Homography rotation from frame k-1 -> k
            # Build per-frame lookup
            j0 = np.flatnonzero(fi == (k - 1))
            j1 = np.flatnonzero(fi == k)
            common, u0, u1 = np.intersect1d(pi[j0], pi[j1], return_indices=True)

            rot_updated = False
            if len(common) >= 8:
                q0 = uv[j0[u0]]
                q1 = uv[j1[u1]]
                # Pixel displacement guard: pure static camera if tracks move < 0.15 px
                disp = float(np.median(np.linalg.norm(q1 - q0, axis=-1)))
                if disp < 0.15:
                    method_k = "static_zero_disp"
                    rot_updated = True
                else:
                    # Prefer PnP if >=10 ground tracks have registered 3D positions
                    pids_k = pi[j1]
                    uv_k = uv[j1]
                    usable = gnd[pids_k] & np.isfinite(world[pids_k]).all(axis=1)
                    if int(usable.sum()) >= 10:
                        rvec = cv2.Rodrigues(R_seq[k - 1])[0]
                        tvec = (-R_seq[k - 1] @ C_seq[k - 1]).reshape(3, 1)
                        ok_pnp, rr, tt, inl = cv2.solvePnPRansac(
                            world[pids_k[usable]],
                            uv_k[usable],
                            K64,
                            None,
                            rvec,
                            tvec,
                            useExtrinsicGuess=True,
                            iterationsCount=150,
                            reprojectionError=2.5,
                            confidence=0.999,
                            flags=cv2.SOLVEPNP_ITERATIVE,
                        )
                        if ok_pnp and inl is not None and len(inl) >= 8:
                            jj = inl[:, 0]
                            rr, tt = cv2.solvePnPRefineLM(
                                world[pids_k[usable]][jj], uv_k[usable][jj], K64, None, rr, tt
                            )
                            newR = _project_orthonormal(cv2.Rodrigues(rr)[0])
                            newC = -newR.T @ tt.reshape(3)
                            step_deg = _rotation_geodesic_deg(newR @ R_seq[k - 1].T)
                            if step_deg < max_step_deg and newC[2] > 0.05 * L_nom:
                                R_seq[k] = newR
                                C_seq[k] = newC
                                method_k = "pnp"
                                rot_updated = True

                    # 2) Fallback: normalized ray Procrustes / Essential Matrix rotation
                    if not rot_updated:
                        r0 = np.c_[q0, np.ones(len(q0))] @ invK.T
                        r1 = np.c_[q1, np.ones(len(q1))] @ invK.T
                        r0 /= np.maximum(np.linalg.norm(r0, axis=-1, keepdims=True), 1e-8)
                        r1 /= np.maximum(np.linalg.norm(r1, axis=-1, keepdims=True), 1e-8)
                        # RANSAC rotational Wahba/Kabsch (dominant pan/tilt/roll under distant background)
                        best_inliers = None
                        best_dR = np.eye(3)
                        E, mask_e = cv2.findEssentialMat(
                            q0, q1, K64, method=cv2.RANSAC, prob=0.999, threshold=1.5
                        )
                        inlier_mask = (
                            (mask_e[:, 0] > 0) if (mask_e is not None and len(mask_e) == len(q0)) else np.ones(len(q0), dtype=bool)
                        )
                        if int(inlier_mask.sum()) >= 6:
                            H_mat = r0[inlier_mask].T @ r1[inlier_mask]
                            U, _, Vt = np.linalg.svd(H_mat)
                            dR = Vt.T @ U.T
                            if np.linalg.det(dR) < 0:
                                Vt[-1, :] *= -1.0
                                dR = Vt.T @ U.T
                            # Compare residual against Essential pose if E succeeded
                            step_deg = _rotation_geodesic_deg(dR)
                            if step_deg < max_step_deg:
                                R_seq[k] = _project_orthonormal(dR @ R_seq[k - 1])
                                method_k = "klt_rot"
                                rot_updated = True
                            elif E is not None:
                                cnt, rr, _, _ = cv2.recoverPose(E[:3], q0, q1, K64, mask=mask_e)
                                if cnt >= 6 and _rotation_geodesic_deg(rr) < max_step_deg:
                                    R_seq[k] = _project_orthonormal(rr @ R_seq[k - 1])
                                    method_k = "essential"
                                    rot_updated = True

        per_frame_method.append(method_k)
        _register_ground(k)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stats = dict(
        frames=T,
        n_tracks=n_tracks,
        n_obs=int(len(fi)),
        elapsed_ms=float(elapsed_ms),
        ms_per_frame=float(elapsed_ms / max(T, 1)),
        methods={m: per_frame_method.count(m) for m in sorted(set(per_frame_method))},
    )
    return R_seq.astype(np.float32), stats
