"""Checkpoint loading utilities supporting .safetensors, .pt, and Hugging Face Hub."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from .model import QuadrupedReconTransformer

DEFAULT_HF_REPO = "Yoha2ol/PhysFauna"
DEFAULT_HF_FILENAME = "physfauna_online_robust.safetensors"


def _load_state_dict(ckpt_path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    if ckpt_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(ckpt_path), device=str(device))
    raw = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        return raw["model"]
    if isinstance(raw, dict):
        return raw
    raise ValueError(f"Unsupported checkpoint payload in {ckpt_path}")


def load_model(
    ckpt_path: Path | str | None = None,
    *,
    hf_repo: Optional[str] = DEFAULT_HF_REPO,
    filename: str = DEFAULT_HF_FILENAME,
    device: torch.device | str = "cuda",
) -> QuadrupedReconTransformer:
    """Load an eval-mode QuadrupedReconTransformer from a local file or Hugging Face Hub."""
    dev = torch.device(device)
    if ckpt_path is not None:
        resolved = Path(ckpt_path)
    elif hf_repo is not None:
        from huggingface_hub import hf_hub_download

        resolved = Path(hf_hub_download(repo_id=hf_repo, filename=filename))
    else:
        raise ValueError("Provide either ckpt_path or hf_repo.")

    if not resolved.exists():
        raise FileNotFoundError(f"Checkpoint not found: {resolved}")

    sd = _load_state_dict(resolved, dev)
    predict_cam_corr = any(k.startswith("cam_corr_head.") for k in sd)
    model = QuadrupedReconTransformer(predict_cam_corr=predict_cam_corr).to(dev)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model
