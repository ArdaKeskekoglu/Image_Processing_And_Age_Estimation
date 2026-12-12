"""Safe in-memory image decoding, GIF first-frame policy, and coordinate scaling for K2."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError

from backend.schemas.analysis import BoundingBox, ImageInfo

DEFAULT_MAX_ANALYSIS_DIM: int = 1600
_DECODE_ERRORS = (UnidentifiedImageError, OSError, SyntaxError, ValueError)


class ImageLoadError(ValueError):
    """Raised when raw image bytes cannot be decoded into a valid RGB array."""


@dataclass(frozen=True)
class LoadedImage:
    """In-memory RGB/grayscale representation with original pixel-space scale factors."""

    rgb: np.ndarray
    gray: np.ndarray
    original_width: int
    original_height: int
    work_width: int
    work_height: int
    scale_x: float
    scale_y: float
    detected_format: str
    frame_analyzed: int | None


def _resize_if_needed(
    rgb_img: Image.Image,
    max_analysis_dim: int,
) -> tuple[Image.Image, int, int]:
    """Downscale image preserving aspect ratio when its longest edge exceeds max_analysis_dim."""
    orig_w, orig_h = rgb_img.size
    longest_edge = max(orig_w, orig_h)
    if longest_edge <= max_analysis_dim:
        return rgb_img, orig_w, orig_h
    ratio = max_analysis_dim / float(longest_edge)
    work_w = max(1, int(round(orig_w * ratio)))
    work_h = max(1, int(round(orig_h * ratio)))
    return rgb_img.resize((work_w, work_h), Image.Resampling.LANCZOS), work_w, work_h


def _validate_decoded_dimensions(
    orig_w: int,
    orig_h: int,
    image_info: ImageInfo | None,
) -> None:
    if orig_w <= 0 or orig_h <= 0:
        raise ImageLoadError(f"Invalid image dimensions: {orig_w}x{orig_h}")
    if image_info is not None and (image_info.width != orig_w or image_info.height != orig_h):
        raise ImageLoadError(
            f"Decoded dimensions ({orig_w}x{orig_h}) do not match "
            f"ImageInfo ({image_info.width}x{image_info.height})."
        )


def load_image_for_forgery(
    image_bytes: bytes,
    image_info: ImageInfo | None = None,
    *,
    max_analysis_dim: int = DEFAULT_MAX_ANALYSIS_DIM,
) -> LoadedImage:
    """Decode raw image bytes in memory, enforcing GIF first-frame and controlled scaling.

    Never writes uploaded image data to disk. Preserves exact scale factors so any
    bounding box computed in working space can be mapped back to original pixels.
    """
    if not image_bytes:
        raise ImageLoadError("Empty image payload cannot be decoded.")
    if max_analysis_dim <= 0:
        raise ValueError("max_analysis_dim must be positive.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            detected_format = (img.format or (image_info.format if image_info else "")).upper()
            if detected_format == "GIF":
                img.seek(0)
                frame_analyzed: int | None = 0
            else:
                frame_analyzed = image_info.frame_analyzed if image_info else None

            rgb_img = img.convert("RGB")
            orig_w, orig_h = rgb_img.size
            _validate_decoded_dimensions(orig_w, orig_h, image_info)

            work_img, work_w, work_h = _resize_if_needed(rgb_img, max_analysis_dim)
            rgb_array = np.asarray(work_img, dtype=np.uint8)
            gray_array = np.asarray(work_img.convert("L"), dtype=np.uint8)
    except ImageLoadError:
        raise
    except _DECODE_ERRORS as exc:
        raise ImageLoadError(f"Failed to decode image bytes: {type(exc).__name__}") from exc

    return LoadedImage(
        rgb=rgb_array,
        gray=gray_array,
        original_width=orig_w,
        original_height=orig_h,
        work_width=work_w,
        work_height=work_h,
        scale_x=work_w / float(orig_w),
        scale_y=work_h / float(orig_h),
        detected_format=detected_format or "UNKNOWN",
        frame_analyzed=frame_analyzed,
    )


def map_bbox_to_original(
    bbox: tuple[float, float, float, float],
    loaded: LoadedImage,
) -> BoundingBox:
    """Project a working-space [x1, y1, x2, y2] box back to original pixel bounds.

    Guarantees 0 <= x1 < x2 <= original_width and 0 <= y1 < y2 <= original_height
    in compliance with backend.schemas.analysis._validate_bbox.
    """
    wx1, wy1, wx2, wy2 = bbox
    if wx2 <= wx1 or wy2 <= wy1:
        raise ValueError(f"Invalid working bbox (x2<=x1 or y2<=y1): {bbox}")

    ox1 = max(0.0, min(float(loaded.original_width), wx1 / loaded.scale_x))
    oy1 = max(0.0, min(float(loaded.original_height), wy1 / loaded.scale_y))
    ox2 = max(0.0, min(float(loaded.original_width), wx2 / loaded.scale_x))
    oy2 = max(0.0, min(float(loaded.original_height), wy2 / loaded.scale_y))

    # Ensure strict positive span after clamping (required by schema x2 > x1, y2 > y1)
    if ox2 <= ox1:
        if ox1 >= float(loaded.original_width):
            ox1 = max(0.0, float(loaded.original_width) - 1.0)
            ox2 = float(loaded.original_width)
        else:
            ox2 = min(float(loaded.original_width), ox1 + 1.0)
    if oy2 <= oy1:
        if oy1 >= float(loaded.original_height):
            oy1 = max(0.0, float(loaded.original_height) - 1.0)
            oy2 = float(loaded.original_height)
        else:
            oy2 = min(float(loaded.original_height), oy1 + 1.0)

    return (round(ox1, 2), round(oy1, 2), round(ox2, 2), round(oy2, 2))
