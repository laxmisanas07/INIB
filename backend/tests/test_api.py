"""Pytest tests for /api/health, /api/metrics, /api/samples, and /api/classify."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import MAX_UPLOAD_BYTES, app

client = TestClient(app)


def _make_png_bytes(size: tuple[int, int] = (64, 64), color: tuple[int, int, int] = (80, 140, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["num_classes"] == 10


def test_metrics_endpoint() -> None:
    response = client.get("/api/metrics")
    assert response.status_code == 200
    data = response.json()
    assert data["dataset"]["name"] == "CIFAR-10"
    assert data["parameter_count"] < 3_000_000
    assert 0.0 <= data["test_accuracy"] <= 1.0
    assert len(data["class_names"]) == 10
    assert len(data["confusion_matrix"]) == 10
    assert all(len(row) == 10 for row in data["confusion_matrix"])
    assert len(data["history"]["train_acc"]) == data["training"]["epochs"]


def test_samples_endpoints() -> None:
    listing = client.get("/api/samples")
    assert listing.status_code == 200
    samples = listing.json()
    assert len(samples) == 10

    first = samples[0]
    img_res = client.get(first["url"])
    assert img_res.status_code == 200
    assert img_res.headers["content-type"].startswith("image/png")

    missing = client.get("/api/samples/not_a_class")
    assert missing.status_code == 404


def test_classify_valid_image() -> None:
    png_bytes = _make_png_bytes((48, 48), (120, 180, 240))
    response = client.post(
        "/api/classify",
        files={"file": ("test.png", png_bytes, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] in data["top5"][0]["class_name"]
    assert len(data["top5"]) == 5
    confidences = [item["confidence"] for item in data["top5"]]
    assert confidences == sorted(confidences, reverse=True)
    assert all(0.0 <= c <= 1.0 for c in confidences)
    assert data["gradcam_overlay"].startswith("data:image/png;base64,")
    assert data["gradcam_heatmap"].startswith("data:image/png;base64,")
    assert data["original_image"].startswith("data:image/png;base64,")


def test_classify_sample_image() -> None:
    sample_path = Path("ml/artifacts/samples/airplane.png")
    assert sample_path.exists()
    with sample_path.open("rb") as fh:
        response = client.post(
            "/api/classify",
            files={"file": ("airplane.png", fh.read(), "image/png")},
        )
    assert response.status_code == 200
    data = response.json()
    assert len(data["top5"]) == 5
    assert data["gradcam_overlay"].startswith("data:image/png;base64,")


def test_classify_rejects_bad_content_type() -> None:
    response = client.post(
        "/api/classify",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_classify_rejects_corrupted_image() -> None:
    response = client.post(
        "/api/classify",
        files={"file": ("fake.png", b"not actually a png", "image/png")},
    )
    assert response.status_code == 400
    assert "corrupted" in response.json()["detail"].lower()


def test_classify_rejects_empty_file() -> None:
    response = client.post(
        "/api/classify",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert response.status_code == 400


def test_classify_rejects_oversized_file() -> None:
    oversized = b"\x00" * (MAX_UPLOAD_BYTES + 1)
    response = client.post(
        "/api/classify",
        files={"file": ("huge.png", oversized, "image/png")},
    )
    assert response.status_code == 413
    assert "5 MB" in response.json()["detail"]
