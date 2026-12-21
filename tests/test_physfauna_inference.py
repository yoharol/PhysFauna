"""Unit tests for the standalone pure-PyTorch physfauna inference and dataset package."""
from __future__ import annotations

import importlib
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from physfauna.checkpoint import load_model
from physfauna.dataset_io import PhysFaunaPairedDataset, load_metadata
from physfauna.model import QuadrupedReconTransformer
from physfauna.pipeline import compute_bone_cv_pct, keypoints_to_3d, predict_full_clip, save_prediction_npz


class PhysFaunaInferenceTests(unittest.TestCase):
    def test_standalone_imports(self):
        for mod in (
            "physfauna",
            "physfauna.kinematics",
            "physfauna.model",
            "physfauna.klt_camera",
            "physfauna.vitpose",
            "physfauna.detector",
            "physfauna.checkpoint",
            "physfauna.pipeline",
            "physfauna.dataset_io",
        ):
            with self.subTest(module=mod):
                importlib.import_module(mod)

    def test_predict_full_clip_short_and_long_and_constant_bones(self):
        torch.manual_seed(0)
        model = QuadrupedReconTransformer(predict_cam_corr=True).eval()
        K = torch.tensor([[640.0, 0.0, 320.0], [0.0, 640.0, 180.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        for T in (24, 96):
            with self.subTest(T=T):
                obs_2d = torch.full((T, 17, 2), 320.0, dtype=torch.float32)
                obs_2d[:, :, 1] = 180.0
                obs_gate = torch.ones(T, 17, dtype=torch.float32)
                cam_R = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(T, 1, 1)
                out = predict_full_clip(model, obs_2d, obs_gate, cam_R, K, dt=0.1, rate=1.0, device="cpu")
                self.assertEqual(tuple(out["pts_world"].shape), (T, 17, 3))
                self.assertEqual(tuple(out["stance"].shape), (T, 4))
                self.assertIn("cam_pr_corr_deg", out)
                bcv = compute_bone_cv_pct(out["pts_world"].numpy())
                self.assertLess(bcv, 1e-3)

    def test_checkpoint_roundtrip_safetensors_and_pt(self):
        torch.manual_seed(0)
        model = QuadrupedReconTransformer(predict_cam_corr=True).eval()
        sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            sf_path = td / "m.safetensors"
            pt_path = td / "m.pt"
            save_file(sd, str(sf_path))
            torch.save({"model": sd}, str(pt_path))

            m_sf = load_model(sf_path, device="cpu")
            m_pt = load_model(pt_path, device="cpu")
            for k in sd:
                self.assertTrue(torch.equal(m_sf.state_dict()[k], m_pt.state_dict()[k]))

    def test_dataset_io_tar_and_prepare_aim3d(self):
        import sys
        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from prepare_aim3d import hydrate_dataset

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ds_dir = td / "ds"
            (ds_dir / "motions").mkdir(parents=True)
            aim_dir = td / "aim3d"
            clip_dir = aim_dir / "horse" / "abc123" / "abc123_001"
            clip_dir.mkdir(parents=True)

            # Synthetic 3D clip inside tar.gz
            T = 12
            key = "horse-abc123_001"
            dummy = {
                "pts_world": np.zeros((T, 17, 3), dtype=np.float32),
                "body": np.zeros((T, 3), dtype=np.float32),
                "R_world": np.repeat(np.eye(3, dtype=np.float32)[None], T, axis=0),
                "morph": np.zeros(23, dtype=np.float32),
                "stance": np.ones((T, 4), dtype=bool),
                "contact_prob": np.ones((T, 4), dtype=np.float32),
                "camera_R": np.repeat(np.eye(3, dtype=np.float32)[None], T, axis=0),
                "camera_C": np.zeros((T, 3), dtype=np.float32),
                "K": np.eye(3, dtype=np.float32),
                "obs_2d": np.zeros((T, 17, 2), dtype=np.float32),
                "obs_gate": np.ones((T, 17), dtype=np.float32),
                "projected": np.zeros((T, 17, 2), dtype=np.float32),
                "dt": np.float32(0.1),
                "rate": np.float32(1.0),
            }
            tmp_npz = td / f"{key}.npz"
            save_prediction_npz(tmp_npz, dummy)
            with tarfile.open(ds_dir / "motions/horse.tar.gz", "w:gz") as tf:
                tf.add(tmp_npz, arcname=f"{key}.npz")

            row = {
                "clip_key": key,
                "species": "horse",
                "source_group": "abc123",
                "split": "test",
                "passed": True,
                "tier": "verified",
                "num_frames": T,
                "dt": 0.1,
                "rate": 1.0,
                "aim3d_clip_id": "abc123_001",
                "scores": {"image": 95.0, "continuity": 100.0, "evidence": 92.0, "ground": 98.0, "dynamics": 97.0},
            }
            (ds_dir / "metadata.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

            # Verify direct tar loading
            rows = load_metadata(ds_dir, split="test", species="horse", tier="verified")
            self.assertEqual(len(rows), 1)
            ds = PhysFaunaPairedDataset(ds_dir, split="test", tier="verified")
            item = ds[0]
            self.assertEqual(item["clip_key"], key)
            self.assertEqual(tuple(item["pts_world"].shape), (T, 17, 3))
            ds.close()

            # Verify AiM3D hydration with captions.txt + metadata + dummy mp4
            (clip_dir / "captions.txt").write_text("A horse trots steadily across a field.", encoding="utf-8")
            (clip_dir / "clip.mp4").write_bytes(b"")
            meta = {"crop_width": 100, "crop_height": 100, "video_frame_width": 640, "video_frame_height": 360, "video_frame_time": 0.0}
            (clip_dir / "0000_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            np.savetxt(clip_dir / "0000_keypoint.txt", np.ones((17, 3), dtype=np.float32) * 10.0)

            out_dir = td / "hydrated"
            stats = hydrate_dataset(ds_dir, aim_dir, out_dir)
            self.assertEqual(stats["matched_clip"], 1)
            self.assertEqual(stats["with_caption"], 1)
            self.assertEqual(stats["with_video"], 1)

            paired_ds = PhysFaunaPairedDataset(out_dir, manifest_name="paired_manifest.jsonl")
            # Copy motions symlink so paired_ds reads the tar archive
            (out_dir / "motions").symlink_to(ds_dir / "motions")
            pitem = paired_ds[0]
            self.assertEqual(pitem["text_prompt"], "A horse trots steadily across a field.")
            self.assertTrue(pitem["video_path"].endswith("clip.mp4"))
            paired_ds.close()


if __name__ == "__main__":
    unittest.main()
