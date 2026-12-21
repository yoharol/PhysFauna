"""PhysFauna: Pure-PyTorch video-to-3D quadruped motion inference and dataset tools."""
from .checkpoint import DEFAULT_HF_FILENAME, DEFAULT_HF_REPO, load_model
from .dataset_io import PhysFaunaPairedDataset, load_metadata
from .pipeline import keypoints_to_3d, predict_full_clip, save_prediction_npz, video_to_3d

__all__ = [
    "DEFAULT_HF_REPO",
    "DEFAULT_HF_FILENAME",
    "load_model",
    "predict_full_clip",
    "keypoints_to_3d",
    "video_to_3d",
    "save_prediction_npz",
    "load_metadata",
    "PhysFaunaPairedDataset",
]
