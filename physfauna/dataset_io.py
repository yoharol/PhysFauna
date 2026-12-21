"""Lightweight dataset reader for the PhysFauna 23-species 3D motion corpus."""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def load_metadata(
    dataset_dir: Path | str,
    *,
    split: Optional[str] = None,
    species: Optional[str] = None,
    tier: Optional[str] = None,
    manifest_name: str = "metadata.jsonl",
) -> list[dict[str, Any]]:
    """Load clip metadata rows with optional split/species/tier filtering."""
    path = Path(dataset_dir) / manifest_name
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if split is not None and row.get("split") != split:
                continue
            if species is not None and row.get("species") != species:
                continue
            if tier == "verified" and not row.get("passed", False):
                continue
            rows.append(row)
    return rows


class PhysFaunaPairedDataset(Dataset):
    """PyTorch Dataset reading .npz clips directly from extracted dirs or motions/<species>.tar.gz.

    Works both standalone (2D + 3D + contact + camera) and hydrated via scripts/prepare_aim3d.py
    (with text_prompt and video_path populated).
    """

    def __init__(
        self,
        dataset_dir: Path | str,
        *,
        split: Optional[str] = None,
        species: Optional[str] = None,
        tier: Optional[str] = None,
        manifest_name: str = "metadata.jsonl",
    ):
        self.root = Path(dataset_dir)
        self.rows = load_metadata(
            self.root, split=split, species=species, tier=tier, manifest_name=manifest_name
        )
        self._tar_cache: dict[str, tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _read_from_tar(self, species: str, key: str) -> dict[str, np.ndarray]:
        if species not in self._tar_cache:
            tar_path = self.root / "motions" / f"{species}.tar.gz"
            tf = tarfile.open(tar_path, "r:gz")
            members = {Path(m.name).name: m for m in tf.getmembers() if m.isfile()}
            self._tar_cache[species] = (tf, members)
        tf, members = self._tar_cache[species]
        info = members[f"{key}.npz"]
        extracted = tf.extractfile(info)
        if extracted is None:
            raise FileNotFoundError(f"Could not extract {key}.npz from {species}.tar.gz")
        buf = io.BytesIO(extracted.read())
        with np.load(buf, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        key = row["clip_key"]
        species = row["species"]

        npz_rel = row.get("npz_path")
        npz_path = (self.root / npz_rel) if npz_rel else (self.root / "clips" / species / f"{key}.npz")
        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as d:
                arrays = {k: d[k] for k in d.files}
        else:
            arrays = self._read_from_tar(species, key)

        item: dict[str, Any] = {
            "clip_key": key,
            "species": species,
            "split": row.get("split"),
            "passed": bool(row.get("passed", False)),
            "text_prompt": row.get("text_prompt"),
            "video_path": row.get("video_path"),
            "scores": row.get("scores"),
        }
        for k, v in arrays.items():
            item[k] = torch.from_numpy(v) if isinstance(v, np.ndarray) and v.ndim > 0 else v
        return item

    def close(self) -> None:
        for tf, _ in self._tar_cache.values():
            tf.close()
        self._tar_cache.clear()
