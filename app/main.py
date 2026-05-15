from __future__ import annotations

import base64
import binascii
import io
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image, UnidentifiedImageError

from app.config import Settings, get_settings
from app.model_runner import InferenceOptions, ModelRunner, ModelRunnerError
from app.schemas import (
    HealthResponse,
    ImageGenerationRequest,
    ImageResult,
    ImagesResponse,
    ModelCard,
    ModelsResponse,
    OpenAIErrorBody,
    OpenAIErrorResponse,
)

LOGGER = logging.getLogger("flyai_i2i_server")
AUTH_SCHEME = HTTPBearer(auto_error=False)


class OpenAIHTTPError(Exception):
    def __init__(
        self,
        *,
        message: str,
        error_type: str,
        status_code: int,
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.body = OpenAIErrorResponse(
            error=OpenAIErrorBody(
                message=message,
                type=error_type,
                param=param,
                code=code,
            )
        )


def create_app() -> FastAPI:
    settings = get_settings()
    runner = ModelRunner(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logging.basicConfig(
            level=getattr(logging, settings.log_level.upper(), logging.INFO),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )

        if settings.preload_model:
            LOGGER.info("Preloading model from %s", settings.model_path)
            await runner.warmup()
        yield

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.runner = runner
    app.mount("/outputs", StaticFiles(directory=settings.output_dir), name="outputs")

    @app.exception_handler(OpenAIHTTPError)
    async def openai_http_error_handler(_: Request, exc: OpenAIHTTPError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.body.model_dump())

    @app.exception_handler(ModelRunnerError)
    async def model_runner_error_handler(_: Request, exc: ModelRunnerError) -> JSONResponse:
        error = OpenAIErrorResponse(
            error=OpenAIErrorBody(
                message=str(exc),
                type="server_error",
                code="model_runtime_error",
            )
        )
        return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=error.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        error = OpenAIErrorResponse(
            error=OpenAIErrorBody(
                message=str(exc),
                type="invalid_request_error",
                code="validation_error",
            )
        )
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=error.model_dump())

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "HTTP error"
        error = OpenAIErrorResponse(
            error=OpenAIErrorBody(
                message=detail,
                type="invalid_request_error",
                code="http_error",
            )
        )
        return JSONResponse(status_code=exc.status_code, content=error.model_dump())

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {"message": f"{settings.app_name} is running"}

    @app.get("/healthz", response_model=HealthResponse)
    @app.get("/health", response_model=HealthResponse, include_in_schema=False)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=runner.is_loaded,
            model_path=str(settings.model_path),
        )

    @app.get("/readyz", response_model=HealthResponse)
    async def ready() -> HealthResponse:
        status_name: Literal["ok", "degraded"] = "ok" if settings.model_path.exists() else "degraded"
        return HealthResponse(
            status=status_name,
            model_loaded=runner.is_loaded,
            model_path=str(settings.model_path),
        )

    @app.get(f"{settings.api_prefix}/models", response_model=ModelsResponse)
    async def list_models(_: None = Depends(_require_api_key)) -> ModelsResponse:
        return ModelsResponse(
            data=[
                ModelCard(
                    id=settings.model_name,
                    created=int(settings.model_path.stat().st_mtime) if settings.model_path.exists() else int(time.time()),
                )
            ]
        )

    @app.post(f"{settings.api_prefix}/images/generations", response_model=ImagesResponse)
    async def generate_image(
        payload: ImageGenerationRequest,
        request: Request,
        _: None = Depends(_require_api_key),
    ) -> ImagesResponse:
        _validate_model_name(payload.model, settings)
        _validate_inference_params(
            prompt=payload.prompt,
            n=payload.n,
            num_inference_steps=payload.num_inference_steps,
            max_sequence_length=payload.max_sequence_length,
            settings=settings,
        )
        width, height = _parse_size(payload.size)

        images = await runner.infer(
            InferenceOptions(
                prompt=payload.prompt,
                images=None,
                negative_prompt=payload.negative_prompt,
                num_images=payload.n,
                num_inference_steps=payload.num_inference_steps,
                true_cfg_scale=payload.true_cfg_scale,
                max_sequence_length=payload.max_sequence_length,
                width=width,
                height=height,
                seed=payload.seed,
            )
        )
        return _build_images_response(
            images=images,
            prompt=payload.prompt,
            response_format=payload.response_format,
            request=request,
            settings=settings,
        )

    @app.post(f"{settings.api_prefix}/images/edits", response_model=ImagesResponse)
    async def edit_image(
        request: Request,
        image: Annotated[list[UploadFile], File(...)],
        prompt: Annotated[str, Form(...)],
        model: Annotated[str | None, Form()] = None,
        mask: Annotated[UploadFile | None, File()] = None,
        n: Annotated[int, Form()] = 1,
        size: Annotated[str | None, Form()] = None,
        response_format: Annotated[Literal["url", "b64_json"], Form()] = "b64_json",
        user: Annotated[str | None, Form()] = None,
        negative_prompt: Annotated[str | None, Form()] = None,
        num_inference_steps: Annotated[int, Form()] = settings.default_num_inference_steps,
        true_cfg_scale: Annotated[float, Form()] = settings.default_true_cfg_scale,
        max_sequence_length: Annotated[int, Form()] = settings.default_max_sequence_length,
        seed: Annotated[int | None, Form()] = None,
        _: None = Depends(_require_api_key),
    ) -> ImagesResponse:
        del user
        _validate_model_name(model, settings)
        _validate_inference_params(
            prompt=prompt,
            n=n,
            num_inference_steps=num_inference_steps,
            max_sequence_length=max_sequence_length,
            settings=settings,
            mask_provided=mask is not None,
        )

        width, height = _parse_size(size)
        source_images = [await _read_upload_image(file) for file in image]
        images = await runner.infer(
            InferenceOptions(
                prompt=prompt,
                images=source_images,
                negative_prompt=negative_prompt,
                num_images=n,
                num_inference_steps=num_inference_steps,
                true_cfg_scale=true_cfg_scale,
                max_sequence_length=max_sequence_length,
                width=width,
                height=height,
                seed=seed,
            )
        )
        return _build_images_response(
            images=images,
            prompt=prompt,
            response_format=response_format,
            request=request,
            settings=settings,
        )

    return app


async def _require_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(AUTH_SCHEME),
    settings: Settings = Depends(get_settings),
) -> None:
    if not settings.api_key:
        return

    if credentials is None or credentials.scheme.lower() != "bearer" or credentials.credentials != settings.api_key:
        raise OpenAIHTTPError(
            message="Invalid or missing API key.",
            error_type="authentication_error",
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="invalid_api_key",
        )


def _validate_model_name(requested_model: str | None, settings: Settings) -> None:
    if requested_model in (None, "", settings.model_name):
        return

    raise OpenAIHTTPError(
        message=f"Unsupported model `{requested_model}`. Available model: `{settings.model_name}`.",
        error_type="invalid_request_error",
        status_code=status.HTTP_400_BAD_REQUEST,
        param="model",
        code="model_not_found",
    )


def _validate_inference_params(
    *,
    prompt: str,
    n: int,
    num_inference_steps: int,
    max_sequence_length: int,
    settings: Settings,
    mask_provided: bool = False,
) -> None:
    if not prompt.strip():
        raise OpenAIHTTPError(
            message="`prompt` must not be empty.",
            error_type="invalid_request_error",
            status_code=status.HTTP_400_BAD_REQUEST,
            param="prompt",
            code="invalid_prompt",
        )

    if mask_provided:
        raise OpenAIHTTPError(
            message="The `mask` field is not supported by this Qwen image editing pipeline.",
            error_type="invalid_request_error",
            status_code=status.HTTP_400_BAD_REQUEST,
            param="mask",
            code="unsupported_parameter",
        )

    if not 1 <= n <= settings.max_images_per_request:
        raise OpenAIHTTPError(
            message=f"`n` must be between 1 and {settings.max_images_per_request}.",
            error_type="invalid_request_error",
            status_code=status.HTTP_400_BAD_REQUEST,
            param="n",
            code="invalid_n",
        )

    if not 1 <= num_inference_steps <= 100:
        raise OpenAIHTTPError(
            message="`num_inference_steps` must be between 1 and 100.",
            error_type="invalid_request_error",
            status_code=status.HTTP_400_BAD_REQUEST,
            param="num_inference_steps",
            code="invalid_num_inference_steps",
        )

    if not 1 <= max_sequence_length <= 1024:
        raise OpenAIHTTPError(
            message="`max_sequence_length` must be between 1 and 1024.",
            error_type="invalid_request_error",
            status_code=status.HTTP_400_BAD_REQUEST,
            param="max_sequence_length",
            code="invalid_max_sequence_length",
        )


async def _read_upload_image(file: UploadFile) -> Image.Image:
    try:
        payload = await file.read()
        image = Image.open(io.BytesIO(payload))
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise OpenAIHTTPError(
            message=f"Unable to decode image file `{file.filename or 'upload'}`.",
            error_type="invalid_request_error",
            status_code=status.HTTP_400_BAD_REQUEST,
            param="image",
            code="invalid_image",
        ) from exc


def _parse_size(size: str | None) -> tuple[int | None, int | None]:
    if not size:
        return None, None

    try:
        width_text, height_text = size.lower().split("x", maxsplit=1)
        width = int(width_text)
        height = int(height_text)
    except ValueError as exc:
        raise OpenAIHTTPError(
            message="`size` must look like `1024x1024`.",
            error_type="invalid_request_error",
            status_code=status.HTTP_400_BAD_REQUEST,
            param="size",
            code="invalid_size",
        ) from exc

    if width <= 0 or height <= 0:
        raise OpenAIHTTPError(
            message="`size` must contain positive integers.",
            error_type="invalid_request_error",
            status_code=status.HTTP_400_BAD_REQUEST,
            param="size",
            code="invalid_size",
        )

    multiple = 16
    width = max(multiple, width // multiple * multiple)
    height = max(multiple, height // multiple * multiple)
    return width, height


def _build_images_response(
    *,
    images: list[Image.Image],
    prompt: str,
    response_format: Literal["url", "b64_json"],
    request: Request,
    settings: Settings,
) -> ImagesResponse:
    items: list[ImageResult] = []

    for image in images:
        if response_format == "b64_json":
            items.append(
                ImageResult(
                    b64_json=_image_to_b64(image),
                    revised_prompt=prompt,
                )
            )
            continue

        filename = _persist_image(image=image, output_dir=settings.output_dir)
        items.append(
            ImageResult(
                url=_build_output_url(filename=filename, request=request, settings=settings),
                revised_prompt=prompt,
            )
        )

    return ImagesResponse(created=int(time.time()), data=items)


def _image_to_b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    try:
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    except (ValueError, binascii.Error) as exc:
        raise OpenAIHTTPError(
            message="Failed to encode the generated image.",
            error_type="server_error",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="image_encoding_failed",
        ) from exc


def _persist_image(*, image: Image.Image, output_dir: Path) -> str:
    filename = f"{uuid.uuid4().hex}.png"
    destination = output_dir / filename
    image.save(destination, format="PNG")
    return filename


def _build_output_url(*, filename: str, request: Request, settings: Settings) -> str:
    if settings.response_base_url:
        return f"{settings.response_base_url.rstrip('/')}/outputs/{filename}"
    return str(request.base_url).rstrip("/") + f"/outputs/{filename}"


app = create_app()
