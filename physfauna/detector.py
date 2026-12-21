"""Open-vocabulary quadruped animal detector and temporal tracker."""
from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import torch
from PIL import Image

COCO_ANIMAL_LABELS = {16, 17, 18, 19, 20, 21, 22, 23, 24, 25}

DEFAULT_ANIMAL_PROMPT = (
    "animal. quadruped. dog. cat. horse. deer. cow. sheep. goat. "
    "bear. tiger. lion. leopard. wolf. fox. elephant. zebra. rabbit."
)

# Reject giant full-frame background boxes or rider/person-only false positives
_REJECT_LABEL_WORDS = ("person", "human", "man", "woman", "rider", "jockey", "grass", "snow", "ground", "background")


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    bb = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(aa + bb - inter, 1e-6)


def _pad_box(box: np.ndarray, W: int, H: int, pad_frac: float) -> np.ndarray:
    bw = float(box[2] - box[0])
    bh = float(box[3] - box[1])
    x0 = max(0.0, float(box[0] - pad_frac * bw))
    y0 = max(0.0, float(box[1] - pad_frac * bh))
    x1 = min(float(W), float(box[2] + pad_frac * bw))
    y1 = min(float(H), float(box[3] + pad_frac * bh))
    return np.array([x0, y0, max(x1, x0 + 24.0), max(y1, y0 + 24.0)], dtype=np.float32)


class GroundingDinoAnimalDetector:
    """Zero-shot open-vocabulary animal detector powered by GroundingDINO-Tiny."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        device: torch.device | str = "cuda",
        box_threshold: float = 0.24,
        text_threshold: float = 0.22,
        batch_size: int = 8,
        prompt: str = DEFAULT_ANIMAL_PROMPT,
    ):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = torch.device(device)
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.batch_size = int(batch_size)
        self.prompt = prompt

        self.processor = AutoProcessor.from_pretrained(model_id)
        if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "size"):
            self.processor.image_processor.size = {"shortest_edge": 480, "longest_edge": 800}
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()

        pp_params = inspect.signature(self.processor.post_process_grounded_object_detection).parameters
        self._thresh_kw = "threshold" if "threshold" in pp_params else "box_threshold"

        # Warmup once
        dummy = Image.fromarray(np.zeros((360, 640, 3), dtype=np.uint8))
        _ = self._infer_batch([dummy], (360, 640))

    @torch.no_grad()
    def _infer_batch(self, pil_images: list[Image.Image], hw: tuple[int, int]) -> list[list[dict]]:
        B = len(pil_images)
        H, W = hw
        inputs = self.processor(
            images=pil_images,
            text=[self.prompt] * B,
            return_tensors="pt",
        ).to(self.device)

        use_amp = self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            outputs = self.model(**inputs)
        pp_kwargs = {
            self._thresh_kw: self.box_threshold,
            "text_threshold": self.text_threshold,
            "target_sizes": [(H, W)] * B,
        }
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            **pp_kwargs,
        )

        batch_out: list[list[dict]] = []
        img_area = float(W * H)
        for res in results:
            boxes = res["boxes"].detach().cpu().numpy()
            scores = res["scores"].detach().cpu().numpy()
            labels = res.get("text_labels")
            if labels is None:
                labels = [""] * len(scores)
            cands: list[dict] = []
            for bx, sc, lbl in zip(boxes, scores, labels):
                lbl_s = str(lbl).strip().lower()
                if any(bad in lbl_s for bad in _REJECT_LABEL_WORDS):
                    continue
                x0, y0, x1, y1 = [float(v) for v in bx]
                x0, y0 = max(0.0, x0), max(0.0, y0)
                x1, y1 = min(float(W), x1), min(float(H), y1)
                area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
                if area < 120.0 or area > 0.96 * img_area:
                    continue
                cands.append({
                    "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                    "score": float(sc),
                    "label": lbl_s or "animal",
                })
            cands.sort(key=lambda d: d["score"], reverse=True)
            # Lightweight class-agnostic NMS (IoU > 0.65) so multi-label hits don't duplicate
            kept: list[dict] = []
            for c in cands:
                bx = np.array(c["bbox"], dtype=np.float32)
                if all(_box_iou(bx, np.array(k["bbox"], dtype=np.float32)) < 0.65 for k in kept):
                    kept.append(c)
            batch_out.append(kept)
        return batch_out

    def detect_frame(self, frame_bgr: np.ndarray) -> list[dict]:
        """Detect all candidate quadruped boxes on a single BGR frame."""
        H, W = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return self._infer_batch([Image.fromarray(rgb)], (H, W))[0]

    @torch.no_grad()
    def detect_clip(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        init_bbox: Optional[Sequence[float]] = None,
        pad_frac: float = 0.08,
    ) -> tuple[np.ndarray, dict]:
        """Detect & track primary quadruped per frame. Returns boxes (T, 5) [x0,y0,x1,y1,score] and stats."""
        T = len(frames_bgr)
        if T == 0:
            return np.zeros((0, 5), dtype=np.float32), {"det_ms_per_frame": 0.0, "det_recall": 0.0}

        H, W = frames_bgr[0].shape[:2]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        pil_all = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_bgr]
        all_cands: list[list[dict]] = []
        for i in range(0, T, self.batch_size):
            all_cands.extend(self._infer_batch(pil_all[i : i + self.batch_size], (H, W)))

        boxes_out = np.zeros((T, 5), dtype=np.float32)
        detected_flags = np.zeros(T, dtype=bool)
        prev_box: Optional[np.ndarray] = None

        if init_bbox is not None and len(init_bbox) >= 4:
            ib = np.array(init_bbox[:4], dtype=np.float32)
            # Snap frame-0 to best overlapping detection if one matches well, else use padded user box
            best_c0 = None
            best_iou0 = 0.25
            for c in all_cands[0]:
                bx = np.array(c["bbox"], dtype=np.float32)
                iou = _box_iou(bx, ib)
                if iou > best_iou0:
                    best_iou0 = iou
                    best_c0 = (bx, float(c["score"]))
            if best_c0 is not None:
                padded = _pad_box(best_c0[0], W, H, pad_frac)
                boxes_out[0] = [padded[0], padded[1], padded[2], padded[3], best_c0[1]]
                prev_box = padded
                detected_flags[0] = True
            else:
                padded = _pad_box(ib, W, H, pad_frac * 0.5)
                boxes_out[0] = [padded[0], padded[1], padded[2], padded[3], 0.90]
                prev_box = padded
                detected_flags[0] = True

        start_t = 1 if prev_box is not None else 0
        diag = float(np.hypot(W, H))

        for t in range(start_t, T):
            cands = all_cands[t]
            chosen = None
            chosen_scr = 0.0
            if cands:
                if prev_box is not None:
                    pcx = 0.5 * (prev_box[0] + prev_box[2])
                    pcy = 0.5 * (prev_box[1] + prev_box[3])
                    best_val = -1e9
                    for c in cands:
                        bx = np.array(c["bbox"], dtype=np.float32)
                        iou = _box_iou(bx, prev_box)
                        cx = 0.5 * (bx[0] + bx[2])
                        cy = 0.5 * (bx[1] + bx[3])
                        dist_norm = float(np.hypot(cx - pcx, cy - pcy)) / max(diag, 1.0)
                        area = max(1.0, float((bx[2] - bx[0]) * (bx[3] - bx[1])))
                        val = float(c["score"]) + 0.85 * iou - 0.80 * dist_norm + 0.05 * (area / (W * H))
                        if val > best_val:
                            best_val = val
                            chosen = bx
                            chosen_scr = float(c["score"])
                else:
                    best_val = -1e9
                    for c in cands:
                        bx = np.array(c["bbox"], dtype=np.float32)
                        area = max(1.0, float((bx[2] - bx[0]) * (bx[3] - bx[1])))
                        cx = 0.5 * (bx[0] + bx[2]) / W
                        cy = 0.5 * (bx[1] + bx[3]) / H
                        dist_c = float(np.hypot(cx - 0.5, cy - 0.5))
                        val = float(c["score"]) * (0.45 + 0.55 * min(1.0, area / (0.15 * W * H))) - 0.15 * dist_c
                        if val > best_val:
                            best_val = val
                            chosen = bx
                            chosen_scr = float(c["score"])

            if chosen is not None:
                padded = _pad_box(chosen, W, H, pad_frac)
                boxes_out[t] = [padded[0], padded[1], padded[2], padded[3], chosen_scr]
                prev_box = padded
                detected_flags[t] = True
            elif prev_box is not None:
                boxes_out[t, :4] = prev_box
                boxes_out[t, 4] = 0.20
            else:
                boxes_out[t] = [0.05 * W, 0.05 * H, 0.95 * W, 0.95 * H, 0.10]

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "det_ms_per_frame": round(dt_ms / max(T, 1), 3),
            "det_recall": round(float(detected_flags.mean()), 3),
            "detector": "grounding-dino-tiny",
        }
        return boxes_out, stats


class CocoFallbackDetector:
    """Fast SSDLite MobileNetV3 COCO animal detector (self-contained torchvision)."""

    def __init__(self, device: torch.device | str = "cuda", score_thresh: float = 0.22):
        import torchvision

        self.device = torch.device(device)
        self.score_thresh = float(score_thresh)
        self.model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights="DEFAULT").to(self.device)
        self.model.eval()
        if self.device.type == "cuda":
            with torch.no_grad():
                _ = self.model([torch.zeros(3, 360, 640, device=self.device, dtype=torch.float32)])

    @torch.no_grad()
    def _detect_raw(self, frame_bgr: np.ndarray) -> list[dict]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ten = torch.from_numpy(rgb).to(device=self.device, dtype=torch.float32).permute(2, 0, 1) / 255.0
        pred = self.model([ten])[0]
        lbls = pred["labels"].detach().cpu().numpy()
        scrs = pred["scores"].detach().cpu().numpy()
        bxs = pred["boxes"].detach().cpu().numpy()
        cands = []
        for i in range(len(lbls)):
            if int(lbls[i]) in COCO_ANIMAL_LABELS and float(scrs[i]) >= self.score_thresh:
                cands.append({"bbox": bxs[i].tolist(), "score": float(scrs[i]), "label": "coco_animal"})
        return cands

    def detect_frame(self, frame_bgr: np.ndarray) -> list[dict]:
        return self._detect_raw(frame_bgr)

    def detect_clip(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        init_bbox: Optional[Sequence[float]] = None,
        pad_frac: float = 0.08,
    ) -> tuple[np.ndarray, dict]:
        T = len(frames_bgr)
        H, W = frames_bgr[0].shape[:2]
        boxes_out = np.zeros((T, 5), dtype=np.float32)
        detected_flags = np.zeros(T, dtype=bool)
        prev_box = np.array(init_bbox, dtype=np.float32) if init_bbox is not None else None

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for t, frm in enumerate(frames_bgr):
            cands = self._detect_raw(frm)
            chosen = None
            chosen_scr = 0.0
            if cands:
                if prev_box is not None:
                    best_val = -1e9
                    for c in cands:
                        bx = np.array(c["bbox"], dtype=np.float32)
                        area = max(1.0, float((bx[2] - bx[0]) * (bx[3] - bx[1])))
                        iou = _box_iou(bx, prev_box)
                        val = float(c["score"]) + 0.75 * iou + 0.05 * (area / (W * H))
                        if val > best_val:
                            best_val = val
                            chosen = bx
                            chosen_scr = float(c["score"])
                else:
                    best_val = -1e9
                    for c in cands:
                        bx = np.array(c["bbox"], dtype=np.float32)
                        area = max(1.0, float((bx[2] - bx[0]) * (bx[3] - bx[1])))
                        cx = 0.5 * (bx[0] + bx[2]) / W
                        cy = 0.5 * (bx[1] + bx[3]) / H
                        dist_c = float(np.hypot(cx - 0.5, cy - 0.5))
                        val = float(c["score"]) * (0.4 + 0.6 * min(1.0, area / (0.15 * W * H))) - 0.15 * dist_c
                        if val > best_val:
                            best_val = val
                            chosen = bx
                            chosen_scr = float(c["score"])
            if chosen is not None:
                padded = _pad_box(chosen, W, H, pad_frac)
                boxes_out[t] = [padded[0], padded[1], padded[2], padded[3], chosen_scr]
                prev_box = padded
                detected_flags[t] = True
            elif prev_box is not None:
                boxes_out[t, :4] = prev_box
                boxes_out[t, 4] = 0.20
            else:
                boxes_out[t] = [0.05 * W, 0.05 * H, 0.95 * W, 0.95 * H, 0.10]

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "det_ms_per_frame": round(dt_ms / max(T, 1), 3),
            "det_recall": round(float(detected_flags.mean()), 3),
            "detector": "coco-ssdlite",
        }
        return boxes_out, stats
