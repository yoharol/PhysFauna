"""Pair the PhysFauna 20,906-clip 3D dataset with a locally downloaded AiM3D / Kirin archive.

Default mode (fast join, CPU-only, minutes):
  Reads PhysFauna's released 3D motions + metadata.jsonl (local or via Hugging Face),
  matches each clip against your AiM3D directory, attaches captions.txt (text_prompt)
  and video path, and writes paired_manifest.jsonl.

Optional --run-inference mode:
  Runs the released PhysFauna checkpoint directly on AiM3D 2D keypoint tracks (plus
  Raw KLT camera rotations when videos are present) to generate 3D motion from scratch.
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

from physfauna.checkpoint import DEFAULT_HF_REPO
from physfauna.dataset_io import PhysFaunaPairedDataset, load_metadata

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def _parse_aim3d_clip_dir(clip_dir: Path) -> dict[str, Any]:
    """Extract caption text, video path, and optional 2D keypoint tracks from an AiM3D clip directory."""
    info: dict[str, Any] = {"text_prompt": None, "video_path": None, "obs_2d": None, "obs_gate": None, "dt": 0.1}

    cap_file = clip_dir / "captions.txt"
    if cap_file.exists():
        text = cap_file.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            info["text_prompt"] = text

    for ext in VIDEO_EXTS:
        vids = sorted(clip_dir.glob(f"*{ext}"))
        if vids:
            info["video_path"] = str(vids[0])
            break

    metas = sorted(clip_dir.glob("*_metadata.json"))
    if metas:
        xy_list, gate_list, t_list = [], [], []
        for mp in metas:
            kp_path = mp.with_name(mp.name.replace("_metadata.json", "_keypoint.txt"))
            if not kp_path.exists():
                continue
            meta = json.loads(mp.read_text(encoding="utf-8"))
            q = np.loadtxt(kp_path, dtype=np.float32)
            if q.ndim != 2 or q.shape[0] < 17:
                continue
            q = q[:17]
            cw = float(meta.get("crop_width", 1.0))
            ch = float(meta.get("crop_height", 1.0))
            vw = float(meta.get("video_frame_width", cw))
            vh = float(meta.get("video_frame_height", ch))
            cx = float(meta.get("crop_x", meta.get("x1", 0.0)))
            cy = float(meta.get("crop_y", meta.get("y1", 0.0)))
            sx = float(meta.get("scale_x", 1.0))
            sy = float(meta.get("scale_y", 1.0))
            xy = np.stack([q[:, 0] * sx + cx, q[:, 1] * sy + cy], axis=-1)
            in_bounds = (
                (q[:, 0] >= -0.5) & (q[:, 0] < cw - 0.5)
                & (q[:, 1] >= -0.5) & (q[:, 1] < ch - 0.5)
                & (xy[:, 0] >= -0.5) & (xy[:, 0] < vw - 0.5)
                & (xy[:, 1] >= -0.5) & (xy[:, 1] < vh - 0.5)
            )
            gate = np.where(in_bounds, np.clip(q[:, 2], 0.0, 1.0), 0.0)
            xy_list.append(xy)
            gate_list.append(gate)
            t_list.append(float(meta.get("video_frame_time", len(t_list) * 0.1)))
        if xy_list:
            info["obs_2d"] = np.stack(xy_list, axis=0).astype(np.float32)
            info["obs_gate"] = np.stack(gate_list, axis=0).astype(np.float32)
            if len(t_list) >= 2:
                info["dt"] = float(np.median(np.diff(t_list)))
    return info


def _read_caption_from_zip(zip_path: Path) -> Optional[str]:
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith("captions.txt"):
                txt = z.read(name).decode("utf-8", errors="replace").strip()
                return txt if txt else None
    return None


def find_aim3d_clip(aim3d_dir: Path, species: str, aim3d_clip_id: str) -> tuple[Optional[Path], Optional[Path]]:
    """Locate a clip folder or zip archive inside an extracted AiM3D root."""
    group = aim3d_clip_id.rsplit("_", 1)[0]
    candidates_dir = [
        aim3d_dir / species / group / aim3d_clip_id,
        aim3d_dir / "samples" / species / group / aim3d_clip_id,
        aim3d_dir / species / aim3d_clip_id,
    ]
    for c in candidates_dir:
        if c.is_dir():
            return c, None
    candidates_zip = [
        aim3d_dir / species / f"{aim3d_clip_id}.zip",
        aim3d_dir / species / f"{species}-{aim3d_clip_id}.zip",
    ]
    for z in candidates_zip:
        if z.is_file():
            return None, z
    return None, None


def hydrate_dataset(
    dataset_dir: Path,
    aim3d_dir: Path,
    out_dir: Path,
    *,
    split: Optional[str] = None,
    species: Optional[str] = None,
    tier: Optional[str] = None,
    run_inference: bool = False,
    ckpt: Optional[Path] = None,
    hf_repo: Optional[str] = None,
    camera_mode: str = "klt",
    device: str = "cuda",
) -> dict[str, int]:
    """Build paired_manifest.jsonl aligning text_prompt + video_path + 2D + 3D."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_metadata(dataset_dir, split=split, species=species, tier=tier)
    manifest_out = out_dir / "paired_manifest.jsonl"

    model = None
    if run_inference:
        from physfauna.checkpoint import load_model
        from physfauna.pipeline import decode_video_frames, keypoints_to_3d, make_default_intrinsics, save_prediction_npz

        model = load_model(ckpt, hf_repo=hf_repo, device=device)
        ds_reader = None
    else:
        ds_reader = PhysFaunaPairedDataset(dataset_dir, split=split, species=species, tier=tier)

    stats = {"total_rows": len(rows), "matched_clip": 0, "with_caption": 0, "with_video": 0, "inferred": 0}
    with manifest_out.open("w", encoding="utf-8") as fout:
        for i, row in enumerate(rows):
            sp = row["species"]
            key = row["clip_key"]
            clip_id = row.get("aim3d_clip_id") or (key[len(sp) + 1 :] if key.startswith(f"{sp}-") else key)
            clip_dir, zip_path = find_aim3d_clip(aim3d_dir, sp, clip_id)

            text_prompt: Optional[str] = None
            video_path: Optional[str] = None
            obs_2d = None
            obs_gate = None
            dt = float(row.get("dt", 0.1))

            if clip_dir is not None:
                stats["matched_clip"] += 1
                parsed = _parse_aim3d_clip_dir(clip_dir)
                text_prompt = parsed["text_prompt"]
                video_path = parsed["video_path"]
                obs_2d = parsed["obs_2d"]
                obs_gate = parsed["obs_gate"]
                dt = float(parsed["dt"])
            elif zip_path is not None:
                stats["matched_clip"] += 1
                text_prompt = _read_caption_from_zip(zip_path)

            if text_prompt:
                stats["with_caption"] += 1
            if video_path:
                stats["with_video"] += 1

            out_entry = dict(row)
            out_entry["text_prompt"] = text_prompt
            out_entry["video_path"] = video_path

            if run_inference and model is not None and obs_2d is not None and obs_gate is not None:
                frames = None
                if camera_mode == "klt" and video_path is not None:
                    frames, _ = decode_video_frames(video_path, target_fps=1.0 / max(dt, 1e-3))
                K = make_default_intrinsics()
                pred = keypoints_to_3d(
                    model, obs_2d, obs_gate, K, dt,
                    rate=float(row.get("rate", 1.0)),
                    frames_bgr=frames,
                    camera_mode=camera_mode,
                    device=device,
                )
                rel_npz = Path("clips") / sp / f"{key}.npz"
                save_prediction_npz(out_dir / rel_npz, pred)
                out_entry["npz_path"] = str(rel_npz)
                stats["inferred"] += 1

            fout.write(json.dumps(out_entry, ensure_ascii=False) + "\n")

    if ds_reader is not None:
        ds_reader.close()
    (out_dir / "pair_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aim3d-dir", type=Path, required=True, help="Root directory of downloaded AiM3D archives")
    ap.add_argument("--dataset-dir", type=Path, default=None, help="Local directory containing PhysFauna metadata.jsonl + motions/")
    ap.add_argument("--hf-dataset-repo", type=str, default=DEFAULT_HF_REPO, help="HF dataset repo ID to snapshot_download")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for paired_manifest.jsonl")
    ap.add_argument("--split", choices=("train", "val", "test"), default=None)
    ap.add_argument("--species", type=str, default=None)
    ap.add_argument("--tier", choices=("all", "verified"), default="all")
    ap.add_argument("--run-inference", action="store_true", help="Recompute 3D motion from scratch using PhysFauna checkpoint")
    ap.add_argument("--ckpt", type=Path, default=None, help="Local checkpoint (used with --run-inference)")
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO, help="HF model repo ID (used with --run-inference)")
    ap.add_argument("--camera-mode", choices=("klt", "level"), default="klt")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    dataset_dir = args.dataset_dir
    if dataset_dir is None:
        if args.hf_dataset_repo is None:
            ap.error("Provide --dataset-dir or --hf-dataset-repo.")
        from huggingface_hub import snapshot_download

        dataset_dir = Path(snapshot_download(repo_id=args.hf_dataset_repo, repo_type="dataset"))

    stats = hydrate_dataset(
        dataset_dir=dataset_dir,
        aim3d_dir=args.aim3d_dir,
        out_dir=args.out_dir,
        split=args.split,
        species=args.species,
        tier=(None if args.tier == "all" else "verified"),
        run_inference=args.run_inference,
        ckpt=args.ckpt,
        hf_repo=args.hf_repo,
        camera_mode=args.camera_mode,
        device=args.device,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
