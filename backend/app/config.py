"""Runtime configuration for K1 application services (Phase 1 / P1-K1)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from backend.schemas.analysis import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    DEFAULT_MAX_MEGAPIXELS,
    SUPPORTED_IMAGE_FORMATS,
)


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    try:
        parsed = float(value.strip())
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _parse_formats(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not value:
        return default
    parsed = tuple(fmt.strip().upper() for fmt in value.split(",") if fmt.strip())
    return parsed or default


@dataclass(frozen=True)
class AppSettings:
    """Validated runtime settings with privacy-by-default constraints."""

    app_env: str = "development"
    app_version: str = "1.0.0-k1-rc1"
    service_name: str = "image-analysis-api"
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_BYTES / (1024 * 1024)
    max_megapixels: float = DEFAULT_MAX_MEGAPIXELS
    module_timeout_seconds: float = 30.0
    allowed_formats: tuple[str, ...] = SUPPORTED_IMAGE_FORMATS
    allow_webp: bool = False
    gif_analyze_first_frame_only: bool = True
    persist_uploads: bool = False
    allow_external_api_calls: bool = False

    @property
    def max_file_size_bytes(self) -> int:
        return int(self.max_file_size_mb * 1024 * 1024)

    @property
    def max_pixels(self) -> int:
        return int(self.max_megapixels * 1_000_000)

    @property
    def effective_allowed_formats(self) -> tuple[str, ...]:
        formats = list(self.allowed_formats)
        if self.allow_webp and "WEBP" not in formats:
            formats.append("WEBP")
        return tuple(formats)

    @classmethod
    def from_env(cls) -> AppSettings:
        return cls(
            app_env=os.getenv("APP_ENV", "development").strip() or "development",
            app_version=os.getenv("APP_VERSION", "1.0.0-k1-rc1").strip() or "1.0.0-k1-rc1",
            max_file_size_mb=_parse_float(os.getenv("MAX_FILE_SIZE_MB"), 10.0),
            max_megapixels=_parse_float(os.getenv("MAX_MEGAPIXELS"), DEFAULT_MAX_MEGAPIXELS),
            module_timeout_seconds=_parse_float(os.getenv("MODULE_TIMEOUT_SECONDS"), 30.0),
            allowed_formats=_parse_formats(os.getenv("ALLOWED_FORMATS"), SUPPORTED_IMAGE_FORMATS),
            allow_webp=_parse_bool(os.getenv("ALLOW_WEBP"), False),
            gif_analyze_first_frame_only=_parse_bool(os.getenv("GIF_ANALYZE_FIRST_FRAME_ONLY"), True),
            persist_uploads=_parse_bool(os.getenv("PERSIST_UPLOADS"), False),
            allow_external_api_calls=_parse_bool(os.getenv("ALLOW_EXTERNAL_API_CALLS"), False),
        )
