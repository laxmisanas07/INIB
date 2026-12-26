"""Pydantic response schemas for the CIFAR-10 classification API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    num_classes: int = 10


class PredictionItem(BaseModel):
    class_name: str
    class_index: int
    confidence: float = Field(..., ge=0.0, le=1.0)


class ClassifyResponse(BaseModel):
    predicted_class: str
    predicted_index: int
    confidence: float = Field(..., ge=0.0, le=1.0)
    top5: list[PredictionItem]
    original_image: str
    gradcam_overlay: str
    gradcam_heatmap: str
    input_size: list[int]
    inference_ms: float


class SampleItem(BaseModel):
    class_name: str
    label: int
    url: str
    test_index: int | None = None
