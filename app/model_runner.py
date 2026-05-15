from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
from PIL import Image

if TYPE_CHECKING:
    import torch

from app.config import Settings


class ModelRunnerError(RuntimeError):
    """Raised when the pipeline cannot be loaded or executed."""


@dataclass(slots=True)
class InferenceOptions:
    prompt: str
    images: Sequence[Image.Image] | None
    negative_prompt: str | None
    num_images: int
    num_inference_steps: int
    true_cfg_scale: float
    max_sequence_length: int
    width: int | None
    height: int | None
    seed: int | None


class ModelRunner:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pipeline: Any | None = None
        self._torch: Any | None = None
        self._load_lock = asyncio.Lock()
        self._inference_lock = asyncio.Lock()
        self._loaded_at: datetime | None = None

    @property
    def model_path(self) -> Path:
        return self._settings.model_path

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def loaded_at(self) -> datetime | None:
        return self._loaded_at

    async def warmup(self) -> None:
        await self._ensure_loaded()

    async def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return

        async with self._load_lock:
            if self._pipeline is not None:
                return
            await anyio.to_thread.run_sync(self._load_sync)

    def _load_sync(self) -> None:
        if not self._settings.model_path.exists():
            raise ModelRunnerError(
                f"Model directory not found: {self._settings.model_path}. "
                "Place the quantized pipeline there before starting inference."
            )

        try:
            import torch
            from diffusers import QwenImageEditPlusPipeline
        except ImportError as exc:
            raise ModelRunnerError(
                "Missing runtime dependencies for the Qwen image pipeline. "
                "Install them with `uv sync` before starting the server."
            ) from exc

        dtype = getattr(torch, self._settings.torch_dtype, None)
        if dtype is None:
            raise ModelRunnerError(f"Unsupported torch dtype: {self._settings.torch_dtype}")

        pipeline = QwenImageEditPlusPipeline.from_pretrained(
            str(self._settings.model_path.resolve()),
            torch_dtype=dtype,
            device_map=self._settings.device_map,
            local_files_only=self._settings.local_files_only,
        )

        self._pipeline = pipeline
        self._torch = torch
        self._loaded_at = datetime.now(UTC)

    async def infer(self, options: InferenceOptions) -> list[Image.Image]:
        await self._ensure_loaded()

        async with self._inference_lock:
            return await anyio.to_thread.run_sync(self._infer_sync, options)

    def _infer_sync(self, options: InferenceOptions) -> list[Image.Image]:
        assert self._pipeline is not None

        generator = self._build_generator(options.seed)
        image_arg: Image.Image | list[Image.Image] | None
        if not options.images:
            image_arg = None
        elif len(options.images) == 1:
            image_arg = options.images[0]
        else:
            image_arg = list(options.images)

        result = self._pipeline(
            image=image_arg,
            prompt=options.prompt,
            negative_prompt=options.negative_prompt,
            true_cfg_scale=options.true_cfg_scale,
            height=options.height,
            width=options.width,
            num_inference_steps=options.num_inference_steps,
            num_images_per_prompt=options.num_images,
            generator=generator,
            output_type="pil",
            max_sequence_length=options.max_sequence_length,
        )

        return list(result.images)

    def _build_generator(self, seed: int | None) -> torch.Generator | None:
        if seed is None or self._torch is None:
            return None

        device = "cpu"
        execution_device = getattr(self._pipeline, "_execution_device", None)
        if execution_device is not None:
            device = execution_device.type

        return self._torch.Generator(device=device).manual_seed(seed)
