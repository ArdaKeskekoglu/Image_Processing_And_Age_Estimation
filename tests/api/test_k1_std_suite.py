"""Structured STD verification suite for K1 scenarios: T01, T02, T03, T04, T09 (P5-K1).

Maps directly to docs/05-test-ve-kalite.md using synthetic in-memory fixtures.
"""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from backend.app.config import AppSettings
from backend.app.main import create_app
from backend.schemas.analysis import (
    AnalysisResponse,
    ErrorCode,
    ErrorResponse,
    MetadataTagState,
    ModuleStatus,
)


def _synth_image(fmt: str, size: tuple[int, int] = (128, 96), **save_kwargs) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=(75, 135, 195))
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _synth_animated_gif(size: tuple[int, int] = (96, 72)) -> bytes:
    buf = io.BytesIO()
    frames = [
        Image.new("RGB", size, color=(40, 80, 120)),
        Image.new("RGB", size, color=(120, 80, 40)),
        Image.new("RGB", size, color=(80, 120, 40)),
    ]
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=90, loop=0)
    return buf.getvalue()


def test_std_t01_us01_jpeg_upload_and_analyze() -> None:
    """STD T01 / US-01: Valid JPEG uploads cleanly and conforms to AnalysisResponse."""
    client = TestClient(create_app())
    resp = client.post(
        "/api/analyze",
        files={"file": ("std_t01.jpg", _synth_image("JPEG", (160, 120)), "image/jpeg")},
    )
    assert resp.status_code == 200
    data = AnalysisResponse.model_validate(resp.json())
    assert data.image_info.format == "JPEG"
    assert (data.image_info.width, data.image_info.height) == (160, 120)
    assert data.image_info.is_animated is False
    assert data.metadata.status == ModuleStatus.OK


def test_std_t02_us01_png_and_gif_first_frame_warning() -> None:
    """STD T02 / US-01: PNG opens cleanly; animated GIF exposes first-frame policy warning."""
    client = TestClient(create_app())

    png_resp = client.post(
        "/api/analyze",
        files={"file": ("std_t02.png", _synth_image("PNG", (120, 90)), "image/png")},
    )
    assert png_resp.status_code == 200
    png_data = AnalysisResponse.model_validate(png_resp.json())
    assert png_data.image_info.format == "PNG"

    gif_resp = client.post(
        "/api/analyze",
        files={"file": ("std_t02.gif", _synth_animated_gif((96, 72)), "image/gif")},
    )
    assert gif_resp.status_code == 200
    gif_data = AnalysisResponse.model_validate(gif_resp.json())
    assert gif_data.image_info.format == "GIF"
    assert gif_data.image_info.is_animated is True
    assert gif_data.image_info.frame_analyzed == 0
    assert gif_data.image_info.frame_policy_note is not None
    assert gif_data.image_info.frame_policy_note in gif_data.warnings


def test_std_t03_us01_corrupt_jpeg_and_fake_extension_rejected() -> None:
    """STD T03 / US-01: Corrupt JPEG and fake .jpg extension return controlled 400 error."""
    client = TestClient(create_app())

    # Fake extension (plain text disguised as JPEG)
    fake_resp = client.post(
        "/api/analyze",
        files={"file": ("std_t03_fake.jpg", b"not-a-valid-image-stream", "image/jpeg")},
    )
    assert fake_resp.status_code == 400
    fake_err = ErrorResponse.model_validate(fake_resp.json())
    assert fake_err.error_code == ErrorCode.INVALID_IMAGE

    # Truncated corrupt JPEG bytes
    valid_jpg = _synth_image("JPEG", (200, 150))
    corrupt_resp = client.post(
        "/api/analyze",
        files={"file": ("std_t03_corrupt.jpg", valid_jpg[: len(valid_jpg) // 3], "image/jpeg")},
    )
    assert corrupt_resp.status_code == 400
    corrupt_err = ErrorResponse.model_validate(corrupt_resp.json())
    assert corrupt_err.error_code == ErrorCode.INVALID_IMAGE


def test_std_t04_us01_oversized_file_and_resolution_rejected_413() -> None:
    """STD T04 / US-01: Oversized file (> limit) returns 413 with clear error code."""
    tight_size_client = TestClient(create_app(settings=AppSettings(max_file_size_mb=2 / 1024)))
    oversized_resp = tight_size_client.post(
        "/api/analyze",
        files={"file": ("std_t04_large.jpg", b"\xff\xd8\xff" + (b"x" * 4096), "image/jpeg")},
    )
    assert oversized_resp.status_code == 413
    err_size = ErrorResponse.model_validate(oversized_resp.json())
    assert err_size.error_code == ErrorCode.FILE_TOO_LARGE

    tight_mp_client = TestClient(create_app(settings=AppSettings(max_megapixels=0.01)))
    oversized_mp_resp = tight_mp_client.post(
        "/api/analyze",
        files={"file": ("std_t04_highres.png", _synth_image("PNG", (200, 200)), "image/png")},
    )
    assert oversized_mp_resp.status_code == 413
    err_mp = ErrorResponse.model_validate(oversized_mp_resp.json())
    assert err_mp.error_code == ErrorCode.IMAGE_RESOLUTION_EXCEEDED


def test_std_t09_us04_tagged_untagged_and_unreadable_metadata() -> None:
    """STD T09 / US-04: AI-tagged, untagged, and unreadable metadata states are clearly distinguished."""
    client = TestClient(create_app())

    # 1. Tagged PNG fixture
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Software", "Midjourney v6 (STD T09 Fixture)")
    tagged_bytes = _synth_image("PNG", (96, 96), pnginfo=pnginfo)
    tagged_resp = client.post(
        "/api/analyze",
        files={"file": ("std_t09_tagged.png", tagged_bytes, "image/png")},
    )
    assert tagged_resp.status_code == 200
    tagged_data = AnalysisResponse.model_validate(tagged_resp.json())
    assert tagged_data.metadata.status == ModuleStatus.OK
    assert tagged_data.metadata.tag_state == MetadataTagState.FOUND
    assert any(f.field == "Software" and f.is_ai_tag for f in tagged_data.metadata.findings)

    # 2. Untagged JPEG fixture
    untagged_resp = client.post(
        "/api/analyze",
        files={"file": ("std_t09_untagged.jpg", _synth_image("JPEG", (96, 96)), "image/jpeg")},
    )
    assert untagged_resp.status_code == 200
    untagged_data = AnalysisResponse.model_validate(untagged_resp.json())
    assert untagged_data.metadata.status == ModuleStatus.OK
    assert untagged_data.metadata.tag_state == MetadataTagState.NOT_FOUND
    assert "kanıt değildir" in (untagged_data.metadata.message or "").lower()

    # 3. Unreadable XMP fixture (isolated error, HTTP 200 preserved)
    bad_info = PngImagePlugin.PngInfo()
    bad_info.add_text("XML:com.adobe.xmp", "<x:xmpmeta><broken_xml></x:xmpmeta>")
    unreadable_bytes = _synth_image("PNG", (96, 96), pnginfo=bad_info)
    unreadable_resp = client.post(
        "/api/analyze",
        files={"file": ("std_t09_unreadable.png", unreadable_bytes, "image/png")},
    )
    assert unreadable_resp.status_code == 200
    unreadable_data = AnalysisResponse.model_validate(unreadable_resp.json())
    assert unreadable_data.metadata.status == ModuleStatus.ERROR
    assert unreadable_data.metadata.tag_state == MetadataTagState.UNREADABLE
