from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class OpenAIErrorBody(BaseModel):
    message: str
    type: str
    param: str | None = None
    code: str | None = None


class OpenAIErrorResponse(BaseModel):
    error: OpenAIErrorBody


class ImageResult(BaseModel):
    b64_json: str | None = None
    url: str | None = None
    revised_prompt: str | None = None


class ImagesResponse(BaseModel):
    created: int
    data: list[ImageResult]


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "local"


class ModelsResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_path: str


class ImageGenerationRequest(BaseModel):
    model: str | None = None
    prompt: str = Field(min_length=1)
    n: int = Field(default=1, ge=1, le=4)
    size: str | None = None
    response_format: Literal["url", "b64_json"] = "b64_json"
    user: str | None = None
    negative_prompt: str | None = None
    num_inference_steps: int = Field(default=50, ge=1, le=100)
    true_cfg_scale: float = Field(default=4.0, ge=0.0, le=20.0)
    max_sequence_length: int = Field(default=512, ge=1, le=1024)
    seed: int | None = None
