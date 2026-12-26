"""FastAPI server for CIFAR-10 ONNX classification, metrics, samples, and SPA."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from backend.app.model import Cifar10Classifier
from backend.app.schemas import ClassifyResponse, HealthResponse, SampleItem

ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(ROOT_DIR / "ml" / "artifacts")))
FRONTEND_DIST = Path(os.getenv("FRONTEND_DIST", str(ROOT_DIR / "frontend" / "dist")))

MAX_UPLOAD_BYTES = 4 * 1024 * 1024  # 4 MB (fits Vercel 4.5 MB request body limit)
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/gif",
}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF"}

app = FastAPI(
    title="CIFAR-10 Image Classifier API",
    description="Compact residual CNN served with ONNX Runtime + GAP Grad-CAM.",
    version="1.0.0",
    redirect_slashes=False,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

classifier = Cifar10Classifier(ARTIFACTS_DIR)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if classifier.is_loaded else "degraded",
        model_loaded=classifier.is_loaded,
        model_name=classifier.model_name,
        num_classes=len(classifier.class_names),
    )


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    if not classifier.metrics:
        raise HTTPException(status_code=404, detail="metrics.json not found.")
    return classifier.metrics


@app.get("/api/samples", response_model=list[SampleItem])
def list_samples() -> list[SampleItem]:
    samples_meta = classifier.metrics.get("samples", [])
    if samples_meta:
        items = []
        for entry in samples_meta:
            cls_name = entry["class_name"]
            if (classifier.samples_dir / f"{cls_name}.png").exists():
                items.append(
                    SampleItem(
                        class_name=cls_name,
                        label=int(entry["label"]),
                        url=f"/api/samples/{cls_name}",
                        test_index=entry.get("test_index"),
                    )
                )
        return items

    items = []
    for idx, cls_name in enumerate(classifier.class_names):
        if (classifier.samples_dir / f"{cls_name}.png").exists():
            items.append(SampleItem(class_name=cls_name, label=idx, url=f"/api/samples/{cls_name}"))
    return items


@app.get("/api/samples/{class_name}")
def get_sample_image(class_name: str) -> FileResponse:
    if class_name not in classifier.class_names:
        raise HTTPException(status_code=404, detail="Unknown CIFAR-10 sample class.")
    sample_path = (classifier.samples_dir / f"{class_name}.png").resolve()
    if sample_path.parent != classifier.samples_dir.resolve() or not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(sample_path, media_type="image/png")


@app.post("/api/classify", response_model=ClassifyResponse)
async def classify_image(file: UploadFile = File(...)) -> ClassifyResponse:
    if not classifier.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded on the server.")

    content_type = (file.content_type or "").lower().split(";")[0].strip()
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{content_type}'. Upload a JPEG, PNG, WebP, BMP, or GIF image.",
        )

    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 4 MB upload limit.",
        )

    try:
        with Image.open(io.BytesIO(payload)) as img:
            if (img.format or "").upper() not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported image format. Upload a JPEG, PNG, WebP, BMP, or GIF image.",
                )
            img.load()
            result = classifier.predict(img)
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    return ClassifyResponse(**result)


# Serve built React SPA when present (production Docker & local integrated verification).
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    dist_resolved = FRONTEND_DIST.resolve()
    index_file = dist_resolved / "index.html"

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        if full_path:
            candidate = (dist_resolved / full_path).resolve()
            if candidate.is_file() and candidate.is_relative_to(dist_resolved):
                return FileResponse(candidate)
        return FileResponse(index_file)
