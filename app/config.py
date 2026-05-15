from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Local OpenAI-Compatible Image API"
    api_prefix: str = "/v1"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    api_key: str | None = None

    model_name: str = "Qwen-Image-Edit-2511-bnb-int8"
    model_path: Path = Path("artifacts") / "Qwen-Image-Edit-2511-bnb-int8"
    output_dir: Path = Path("outputs")
    preload_model: bool = False

    device_map: str = "auto"
    torch_dtype: str = "bfloat16"
    local_files_only: bool = True
    response_base_url: str | None = None

    default_num_inference_steps: int = 50
    default_true_cfg_scale: float = 4.0
    default_max_sequence_length: int = 512
    max_images_per_request: int = Field(default=4, ge=1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    return settings
