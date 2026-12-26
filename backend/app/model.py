"""ONNX Runtime inference and GAP + Linear Grad-CAM engine (no PyTorch)."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

DEFAULT_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
DEFAULT_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
DEFAULT_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
DISPLAY_SIZE = 256


def _apply_jet_colormap(cam: np.ndarray) -> np.ndarray:
    """Map a normalized [0, 1] 2D heatmap to uint8 RGB using a smooth jet-style ramp."""
    x = np.clip(cam, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def _image_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class Cifar10Classifier:
    """Loads the self-contained ONNX model, linear classifier weights, and metrics."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self.onnx_path = artifacts_dir / "model.onnx"
        self.weights_path = artifacts_dir / "classifier_weights.npz"
        self.metrics_path = artifacts_dir / "metrics.json"
        self.samples_dir = artifacts_dir / "samples"

        self.session: ort.InferenceSession | None = None
        self.input_name: str = "image"
        self.fc_weight: np.ndarray | None = None
        self.metrics: dict[str, Any] = {}
        self.class_names: list[str] = list(DEFAULT_CLASSES)
        self.mean: np.ndarray = DEFAULT_MEAN
        self.std: np.ndarray = DEFAULT_STD
        self.input_size: int = 32

        self._load()

    def _load(self) -> None:
        if self.metrics_path.exists():
            self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            self.class_names = list(self.metrics.get("class_names", DEFAULT_CLASSES))
            self.mean = np.array(self.metrics.get("mean", DEFAULT_MEAN.tolist()), dtype=np.float32)
            self.std = np.array(self.metrics.get("std", DEFAULT_STD.tolist()), dtype=np.float32)
            self.input_size = int(self.metrics.get("input_size", 32))

        if self.onnx_path.exists():
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 1
            sess_options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
            self.input_name = self.session.get_inputs()[0].name

        if self.weights_path.exists():
            data = np.load(str(self.weights_path), allow_pickle=False)
            self.fc_weight = data["weight"].astype(np.float32)

    @property
    def is_loaded(self) -> bool:
        return self.session is not None and self.fc_weight is not None

    @property
    def model_name(self) -> str | None:
        return self.metrics.get("model_name") if self.metrics else None

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Resize to 32x32 and normalize identically to PyTorch training."""
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        resized = rgb.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
        return np.expand_dims(arr, axis=0).astype(np.float32)  # (1, 3, 32, 32)

    def compute_gradcam(self, feature_maps: np.ndarray, class_idx: int) -> np.ndarray:
        """Exact Grad-CAM for GAP + single Linear layer:

        y_c = sum_k w_{c,k} * (1/(H*W) * sum_{i,j} F_k(i,j)) + b_c
        So d(y_c)/d(F_k) is spatially uniform and proportional to w_{c,k}.
        Therefore CAM_c(i,j) = normalize(ReLU(sum_k w_{c,k} * F_k(i,j))).
        """
        assert self.fc_weight is not None
        weights = self.fc_weight[class_idx]  # (C,)
        cam = np.tensordot(weights, feature_maps, axes=(0, 0))  # (H, W)
        cam = np.maximum(cam, 0.0)
        cam_min = float(cam.min())
        cam_max = float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)
        return cam.astype(np.float32)

    def _build_visuals(self, image: Image.Image, cam: np.ndarray) -> tuple[str, str]:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        orig_w, orig_h = rgb.size
        resample = Image.Resampling.NEAREST if max(orig_w, orig_h) <= 64 else Image.Resampling.BILINEAR
        display_base = rgb.resize((DISPLAY_SIZE, DISPLAY_SIZE), resample)

        cam_uint8 = (np.clip(cam, 0.0, 1.0) * 255.0).astype(np.uint8)
        cam_resized = Image.fromarray(cam_uint8, mode="L").resize(
            (DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.BICUBIC
        )
        cam_norm = np.asarray(cam_resized, dtype=np.float32) / 255.0
        heatmap_rgb = _apply_jet_colormap(cam_norm)

        base_arr = np.asarray(display_base, dtype=np.float32)
        alpha = 0.45
        overlay_arr = (1.0 - alpha) * base_arr + alpha * heatmap_rgb.astype(np.float32)
        overlay_img = Image.fromarray(np.clip(overlay_arr, 0, 255).astype(np.uint8), mode="RGB")
        heatmap_img = Image.fromarray(heatmap_rgb, mode="RGB")

        return _image_to_data_url(overlay_img), _image_to_data_url(heatmap_img)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        if not self.is_loaded or self.session is None:
            raise RuntimeError("Model artifacts are not loaded.")

        rgb = ImageOps.exif_transpose(image).convert("RGB")
        orig_size = [int(rgb.size[0]), int(rgb.size[1])]
        tensor = self.preprocess(rgb)

        start = time.perf_counter()
        logits_batch, feat_batch = self.session.run(None, {self.input_name: tensor})
        inference_ms = (time.perf_counter() - start) * 1000.0

        logits = logits_batch[0].astype(np.float32)
        probs = _softmax(logits)
        top_indices = np.argsort(probs)[::-1][:5]

        top5 = [
            {
                "class_name": self.class_names[int(idx)],
                "class_index": int(idx),
                "confidence": round(float(probs[int(idx)]), 6),
            }
            for idx in top_indices
        ]
        top1_idx = int(top_indices[0])

        cam = self.compute_gradcam(feat_batch[0], top1_idx)
        display_resample = Image.Resampling.NEAREST if max(orig_size) <= 64 else Image.Resampling.BILINEAR
        original_display = rgb.resize((DISPLAY_SIZE, DISPLAY_SIZE), display_resample)
        original_url = _image_to_data_url(original_display)
        overlay_url, heatmap_url = self._build_visuals(rgb, cam)

        return {
            "predicted_class": self.class_names[top1_idx],
            "predicted_index": top1_idx,
            "confidence": round(float(probs[top1_idx]), 6),
            "top5": top5,
            "original_image": original_url,
            "gradcam_overlay": overlay_url,
            "gradcam_heatmap": heatmap_url,
            "input_size": orig_size,
            "inference_ms": round(inference_ms, 2),
        }
