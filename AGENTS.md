# AGENTS.md — Guide for AI Coding Assistants

This repository contains **PhysFauna**: a lightweight, pure-PyTorch (zero `mmcv`/`mmpose`) package for:
1. Running **monocular video → world-space 3D quadruped motion** inference (`scripts/infer_video.py`).
2. Loading and hydrating the **23-species, 20,906-clip paired dataset** (`text + video + 2D + 3D`) with official AiM3D archives (`scripts/prepare_aim3d.py`, `physfauna/dataset_io.py`).

Read [`DATA_SCHEMA.md`](DATA_SCHEMA.md) before writing dataloaders or downstream motion models.

---

## Code Map

| File | Purpose |
|---|---|
| `physfauna/model.py` | `QuadrupedReconTransformer` (8-layer Pre-LN Temporal Transformer, `14.8M` params) |
| `physfauna/kinematics.py` | 133-D input feature builder, 17-point constant-bone FK, Gravity-View trajectory integration |
| `physfauna/klt_camera.py` | Bidirectional background KLT + RANSAC camera rotation estimator (`R_LEVEL`) |
| `physfauna/detector.py` | `GroundingDinoAnimalDetector` (Hugging Face `transformers`) + `CocoFallbackDetector` (`torchvision`) |
| `physfauna/vitpose.py` | Pure-PyTorch batched `ViTPoseAPT36K` (256×192, 17 keypoints, flip test) |
| `physfauna/checkpoint.py` | Loads `.safetensors`, `.pt`, or auto-downloads from `Yoha2ol/PhysFauna` via `huggingface_hub` |
| `physfauna/pipeline.py` | `predict_full_clip`, `keypoints_to_3d`, `video_to_3d`, `save_prediction_npz` |
| `physfauna/dataset_io.py` | `load_metadata`, `PhysFaunaPairedDataset` (reads directly from `motions/<species>.tar.gz` or extracted dirs) |
| `scripts/infer_video.py` | CLI for single video, folder of videos, or pre-extracted 2D keypoint `.npz` |
| `scripts/prepare_aim3d.py` | CLI joining released 3D motions with local AiM3D `captions.txt` + videos (or running fresh inference) |

---

## Invariants (Do Not Break)

1. **World frame:** Right-handed, **`+Z` up**, flat ground at **`z = 0`**.
2. **Camera frame:** `+X` right, `+Y` down, `+Z` forward; `x_cam = camera_R @ (x_world - camera_C)`.
3. **Contact order:** Always `(LF, RF, LH, RH)`.
4. **17-point skeleton:** `[0:L_eye, 1:R_eye, 2:nose, 3:withers, 4:pelvis, 5..7:LF, 8..10:RF, 11..13:LH, 14..16:RH]`; paws are `[7, 10, 13, 16]`.
5. **Scale units:** `pts_world`, `body`, and `camera_C` are normalized by clip spine length `S`. Dataset clips also include `S_clip_m` for approximate metric conversion.
6. **Zero `mmcv` / `mmpose` dependency:** Keep `physfauna/` strictly pure PyTorch + OpenCV + SciPy + NumPy.
7. **License separation:** Code is MIT; pretrained weights and the 23-species 3D dataset are **CC BY-NC-SA 4.0** (non-commercial research only). Never redistribute raw AiM3D/YouTube videos or MANN/PFERD mocap arrays.

---

## Quick Verification

```bash
PYTHONPATH=. python -m unittest discover -s tests -p "test_*.py" -v
```
