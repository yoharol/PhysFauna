# PhysFauna: World-Grounded 3D Quadruped Motion & 23-Species Dataset

**Yuhan Wu**<sup>1,2</sup> · **Jenmy Zhang**<sup>2</sup>  
<sup>1</sup>The University of Tokyo · <sup>2</sup>Autodesk Research, Toronto

[![Project Page](https://img.shields.io/badge/Project_Page-GitHub_Pages-1B4965)](https://yuhan-wu.xyz/PhysFauna/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-1E6091)](docs/assets/PhysFauna_paper.pdf)
[![Model](https://img.shields.io/badge/HF_Model-Yoha2ol%2FPhysFauna-FFD21E)](https://huggingface.co/Yoha2ol/PhysFauna)
[![Dataset](https://img.shields.io/badge/HF_Dataset-20%2C906_Clips_(23_Species)-128A70)](https://huggingface.co/datasets/Yoha2ol/PhysFauna)

This repository provides:
1. A **pure-PyTorch, zero-`mmcv` video-to-3D inference toolkit** (`physfauna/` + `scripts/infer_video.py`) that runs on any custom animal video or 2D keypoint sequence.
2. **Dataset hydration tools** (`scripts/prepare_aim3d.py` + `physfauna.PhysFaunaPairedDataset`) to pair our released **20,906-clip, 23-species 3D motion dataset** with official AiM3D text prompts and videos for downstream research (text-to-motion, video-to-motion, retargeting, physics simulation).

> **For AI coding assistants:** See [`AGENTS.md`](AGENTS.md) and [`DATA_SCHEMA.md`](DATA_SCHEMA.md).

---

## Downloads

| Artifact | Location | Size / Count | License |
|---|---|---|---|
| **Pretrained Checkpoint** (`physfauna_online_robust.safetensors`) | [huggingface.co/Yoha2ol/PhysFauna](https://huggingface.co/Yoha2ol/PhysFauna) | 57 MB (`14.8M` params) | CC BY-NC-SA 4.0 |
| **23-Species 3D Motion Dataset** (`metadata.jsonl` + `motions/*.tar.gz`) | [huggingface.co/datasets/Yoha2ol/PhysFauna](https://huggingface.co/datasets/Yoha2ol/PhysFauna) | `20,906` clips (`3,552` verified) | CC BY-NC-SA 4.0 |
| **AiM3D Source Videos & Captions** | [kirin-ani.github.io](https://kirin-ani.github.io/) | Official upstream release | Upstream terms |
| **ViTPose-H (APT-36K)** *(only for raw RGB input)* | [ViTAE-Transformer/ViTPose](https://github.com/ViTAE-Transformer/ViTPose) | `vitpose-h-apt36k.pth` | Upstream terms |

---

## Quick Start

### Install (Lightweight Pure-PyTorch)

```bash
git clone --depth 1 https://github.com/yoharol/PhysFauna.git
cd PhysFauna
pip install -e ".[dino]"
```

No `mmcv`, `mmpose`, `clarabel`, or `casadi` required.

### Path A — Use the Paired 23-Species Dataset (`text + video + 2D + 3D`)

1. Download the official **AiM3D** archive from [kirin-ani.github.io](https://kirin-ani.github.io/) (raw YouTube videos are not mirrored here).
2. Join `captions.txt` and videos with our Hugging Face dataset (`Yoha2ol/PhysFauna`) in one command:

```bash
# Fast join (CPU-only, auto-downloads precomputed 3D motions from Hugging Face)
python scripts/prepare_aim3d.py \
  --aim3d-dir /path/to/AiM3D \
  --hf-dataset-repo Yoha2ol/PhysFauna \
  --out-dir outputs/paired_aim3d

# Or run inference from scratch on AiM3D using our checkpoint
python scripts/prepare_aim3d.py \
  --aim3d-dir /path/to/AiM3D \
  --hf-dataset-repo Yoha2ol/PhysFauna \
  --out-dir outputs/paired_aim3d \
  --run-inference \
  --hf-repo Yoha2ol/PhysFauna
```

Load directly in PyTorch:

```python
from physfauna import PhysFaunaPairedDataset

ds = PhysFaunaPairedDataset("outputs/paired_aim3d", split="train", manifest_name="paired_manifest.jsonl")
sample = ds[0]
# Keys: clip_key, species, text_prompt, video_path, pts_world (T,17,3), obs_2d (T,17,2), stance (T,4), ...
```

See [`DATA_SCHEMA.md`](DATA_SCHEMA.md) for the complete coordinate frame, 17-point skeleton, and field reference.

### Path B — Run on Your Own Videos

```bash
# End-to-end from a single RGB video (or a directory of videos; auto-downloads weights)
python scripts/infer_video.py \
  --input path/to/clip.mp4 \
  --hf-repo Yoha2ol/PhysFauna \
  --vitpose-ckpt checkpoints/vitpose-h-apt36k.pth \
  --camera-mode klt \
  --output outputs/clip.npz \
  --save-preview

# Or from pre-extracted 2D 17-point keypoints (no ViTPose / GroundingDINO needed)
python scripts/infer_video.py \
  --keypoints-npz path/to/tracks.npz \
  --hf-repo Yoha2ol/PhysFauna \
  --output outputs/clip.npz
```

Pass `--detector coco` to use the lightweight `torchvision` SSDLite detector instead of `GroundingDINO-Tiny`.

---

## License & Upstream Attribution

- **Source code** in this repository: **MIT License** ([`LICENSE`](LICENSE)).
- **Pretrained weights & derived 3D dataset** (on Hugging Face): **CC BY-NC-SA 4.0** (non-commercial research and educational use only), because model training uses motion capture from **PFERD** (Li et al., CVPR 2024; CC BY-NC-SA 4.0) and **MANN / AI4Animation** (Zhang et al., SIGGRAPH 2018; non-commercial research/education).
- **Source videos, captions, and raw 2D detections**: Obtain from **AiM3D / Kirin** (Zhao et al., ECCV 2026) and follow its original terms.

---

## Citation

```bibtex
@article{wu2026physfauna,
  title   = {PhysFauna: World-Grounded 3D Quadruped Motion Across Species},
  author  = {Wu, Yuhan and Zhang, Jenmy},
  journal = {arXiv preprint},
  year    = {2026}
}
```
