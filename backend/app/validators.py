"""Content-based image validation enforcing format, byte size, pixel limits, and GIF policy (US-01)."""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

from backend.app.config import AppSettings
from backend.schemas.analysis import ErrorCode, ImageInfo

GIF_FIRST_FRAME_POLICY_NOTE = "GIF görüntülerde yalnızca ilk kare (kare 0) analiz edilir."
DECODE_ERRORS = (UnidentifiedImageError, OSError, SyntaxError, ValueError)


class ImageValidationError(Exception):
    """Structured validation error mapped directly to HTTP 400 / 413 / 415 responses."""

    def __init__(
        self,
        *,
        status_code: int,
        error_code: ErrorCode,
        message: str,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.detail = detail


@dataclass(frozen=True)
class ValidatedImage:
    """In-memory validated image metadata and raw bytes (never persisted by default)."""

    image_info: ImageInfo
    raw_bytes: bytes


@dataclass(frozen=True)
class _HeaderInspection:
    detected_format: str
    width: int
    height: int
    is_animated: bool


def _resolution_exceeded_error(cfg: AppSettings, detail: str) -> ImageValidationError:
    return ImageValidationError(
        status_code=413,
        error_code=ErrorCode.IMAGE_RESOLUTION_EXCEEDED,
        message=f"Görüntü çözünürlüğü {cfg.max_megapixels:g} megapiksel sınırını aşıyor.",
        detail=detail,
    )


def _inspect_and_verify_header(image_bytes: bytes, cfg: AppSettings) -> _HeaderInspection:
    """Pass 1: Read real format, dimensions, animation flags, and run structural verify()."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            detected_format = (img.format or "").upper()
            width, height = img.size
            n_frames = int(getattr(img, "n_frames", 1))
            is_animated_flag = bool(getattr(img, "is_animated", False)) or n_frames > 1

            allowed_formats = cfg.effective_allowed_formats
            if detected_format not in allowed_formats:
                allowed_text = ", ".join(allowed_formats)
                raise ImageValidationError(
                    status_code=415,
                    error_code=ErrorCode.UNSUPPORTED_MEDIA_TYPE,
                    message=(
                        f"Desteklenmeyen görüntü formatı: {detected_format or 'bilinmiyor'}. "
                        f"İzinli formatlar: {allowed_text}."
                    ),
                    detail=f"detected_format={detected_format or 'UNKNOWN'}",
                )

            if width <= 0 or height <= 0:
                raise ImageValidationError(
                    status_code=400,
                    error_code=ErrorCode.INVALID_IMAGE,
                    message="Görüntü boyutları geçersiz.",
                    detail=f"width={width}, height={height}",
                )

            pixel_count = width * height
            if pixel_count > cfg.max_pixels:
                actual_mp = pixel_count / 1_000_000.0
                raise _resolution_exceeded_error(
                    cfg,
                    f"megapixels={actual_mp:.2f}, max_megapixels={cfg.max_megapixels:g}",
                )

            img.verify()
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise _resolution_exceeded_error(cfg, type(exc).__name__) from exc
    except DECODE_ERRORS as exc:
        raise ImageValidationError(
            status_code=400,
            error_code=ErrorCode.INVALID_IMAGE,
            message="Dosya geçerli bir görüntü değil veya bozuk.",
            detail=type(exc).__name__,
        ) from exc

    return _HeaderInspection(
        detected_format=detected_format,
        width=width,
        height=height,
        is_animated=is_animated_flag,
    )


def _decode_first_frame(image_bytes: bytes, detected_format: str, cfg: AppSettings) -> None:
    """Pass 2: Decode pixel buffer (first frame only for GIF) to catch truncated streams."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if detected_format == "GIF" and cfg.gif_analyze_first_frame_only:
                img.seek(0)
            img.load()
    except Image.DecompressionBombError as exc:
        raise _resolution_exceeded_error(cfg, type(exc).__name__) from exc
    except DECODE_ERRORS as exc:
        raise ImageValidationError(
            status_code=400,
            error_code=ErrorCode.INVALID_IMAGE,
            message="Görüntü içeriği bozuk veya eksik; okunamadı.",
            detail=type(exc).__name__,
        ) from exc


def validate_image_bytes(
    image_bytes: bytes,
    settings: AppSettings | None = None,
) -> ValidatedImage:
    """Validate uploaded bytes by inspecting actual file content with Pillow."""
    cfg = settings or AppSettings()
    file_size = len(image_bytes)

    if file_size == 0:
        raise ImageValidationError(
            status_code=400,
            error_code=ErrorCode.INVALID_IMAGE,
            message="Boş dosya yüklenemez. Lütfen geçerli bir görüntü seçin.",
            detail="file_size_bytes=0",
        )

    if file_size > cfg.max_file_size_bytes:
        raise ImageValidationError(
            status_code=413,
            error_code=ErrorCode.FILE_TOO_LARGE,
            message=f"Dosya boyutu {cfg.max_file_size_mb:g} MB sınırını aşıyor.",
            detail=f"file_size_bytes={file_size}, max_bytes={cfg.max_file_size_bytes}",
        )

    header = _inspect_and_verify_header(image_bytes, cfg)
    _decode_first_frame(image_bytes, header.detected_format, cfg)

    is_gif = header.detected_format == "GIF"
    gif_first_frame = is_gif and cfg.gif_analyze_first_frame_only
    image_info = ImageInfo(
        format=header.detected_format,
        width=header.width,
        height=header.height,
        file_size_bytes=file_size,
        is_animated=is_gif and header.is_animated,
        frame_analyzed=0 if gif_first_frame else None,
        frame_policy_note=GIF_FIRST_FRAME_POLICY_NOTE if gif_first_frame else None,
    )
    return ValidatedImage(image_info=image_info, raw_bytes=image_bytes)
