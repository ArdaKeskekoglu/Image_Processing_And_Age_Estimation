"""White-box unit tests for content-based image validation and config (US-01 / P1-K1)."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from backend.app.config import AppSettings
from backend.app.validators import (
    GIF_FIRST_FRAME_POLICY_NOTE,
    ImageValidationError,
    validate_image_bytes,
)
from backend.schemas.analysis import ErrorCode


def _make_image_bytes(fmt: str, size: tuple[int, int] = (64, 48), color: tuple[int, int, int] = (120, 140, 160)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_animated_gif_bytes(size: tuple[int, int] = (40, 30), frames: int = 3) -> bytes:
    buf = io.BytesIO()
    imgs = [Image.new("RGB", size, color=(i * 60, 100, 150)) for i in range(frames)]
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:], duration=100, loop=0)
    return buf.getvalue()


def test_valid_jpeg_and_png_pass_validation() -> None:
    jpg = validate_image_bytes(_make_image_bytes("JPEG", (120, 80)))
    assert jpg.image_info.format == "JPEG"
    assert jpg.image_info.width == 120
    assert jpg.image_info.height == 80
    assert jpg.image_info.is_animated is False
    assert jpg.image_info.frame_analyzed is None
    assert jpg.image_info.frame_policy_note is None

    png = validate_image_bytes(_make_image_bytes("PNG", (90, 60)))
    assert png.image_info.format == "PNG"
    assert png.image_info.width == 90
    assert png.image_info.height == 60


def test_single_frame_and_animated_gif_record_first_frame_policy() -> None:
    single = validate_image_bytes(_make_image_bytes("GIF", (50, 40)))
    assert single.image_info.format == "GIF"
    assert single.image_info.is_animated is False
    assert single.image_info.frame_analyzed == 0
    assert single.image_info.frame_policy_note == GIF_FIRST_FRAME_POLICY_NOTE

    animated = validate_image_bytes(_make_animated_gif_bytes((40, 30), frames=3))
    assert animated.image_info.format == "GIF"
    assert animated.image_info.is_animated is True
    assert animated.image_info.frame_analyzed == 0
    assert animated.image_info.frame_policy_note == GIF_FIRST_FRAME_POLICY_NOTE


def test_empty_and_non_image_payload_rejected_400() -> None:
    with pytest.raises(ImageValidationError) as empty_exc:
        validate_image_bytes(b"")
    assert empty_exc.value.status_code == 400
    assert empty_exc.value.error_code == ErrorCode.INVALID_IMAGE

    with pytest.raises(ImageValidationError) as fake_exc:
        validate_image_bytes(b"This is plain text pretending to be a JPEG file.")
    assert fake_exc.value.status_code == 400
    assert fake_exc.value.error_code == ErrorCode.INVALID_IMAGE


def test_truncated_corrupt_jpeg_rejected_400() -> None:
    valid_jpeg = _make_image_bytes("JPEG", (128, 128))
    corrupted = valid_jpeg[: len(valid_jpeg) // 2]
    with pytest.raises(ImageValidationError) as exc:
        validate_image_bytes(corrupted)
    assert exc.value.status_code == 400
    assert exc.value.error_code == ErrorCode.INVALID_IMAGE


def test_file_size_boundary_below_at_and_above_limit() -> None:
    data = _make_image_bytes("PNG", (32, 32))
    exact_mb = len(data) / (1024 * 1024)

    # Exact size passes
    cfg_exact = AppSettings(max_file_size_mb=exact_mb)
    validated = validate_image_bytes(data, settings=cfg_exact)
    assert validated.image_info.file_size_bytes == len(data)

    # 1 byte over fails with 413
    cfg_smaller = AppSettings(max_file_size_mb=(len(data) - 1) / (1024 * 1024))
    with pytest.raises(ImageValidationError) as exc:
        validate_image_bytes(data, settings=cfg_smaller)
    assert exc.value.status_code == 413
    assert exc.value.error_code == ErrorCode.FILE_TOO_LARGE


def test_megapixel_boundary_below_and_above_limit() -> None:
    # 100 x 100 = 10,000 pixels = 0.01 MP
    img_bytes = _make_image_bytes("PNG", (100, 100))

    ok_cfg = AppSettings(max_megapixels=0.01)
    assert validate_image_bytes(img_bytes, settings=ok_cfg).image_info.width == 100

    tight_cfg = AppSettings(max_megapixels=0.005)
    with pytest.raises(ImageValidationError) as exc:
        validate_image_bytes(img_bytes, settings=tight_cfg)
    assert exc.value.status_code == 413
    assert exc.value.error_code == ErrorCode.IMAGE_RESOLUTION_EXCEEDED


def test_decompression_bomb_error_mapped_to_413(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_bomb(*_args, **_kwargs):
        raise Image.DecompressionBombError("Synthetic decompression bomb")

    monkeypatch.setattr(Image, "open", _raise_bomb)
    with pytest.raises(ImageValidationError) as exc:
        validate_image_bytes(b"dummy-bytes")
    assert exc.value.status_code == 413
    assert exc.value.error_code == ErrorCode.IMAGE_RESOLUTION_EXCEEDED


def test_unsupported_format_rejected_415_and_optional_webp() -> None:
    bmp_bytes = _make_image_bytes("BMP", (32, 32))
    with pytest.raises(ImageValidationError) as bmp_exc:
        validate_image_bytes(bmp_bytes)
    assert bmp_exc.value.status_code == 415
    assert bmp_exc.value.error_code == ErrorCode.UNSUPPORTED_MEDIA_TYPE

    webp_bytes = _make_image_bytes("WEBP", (32, 32))
    with pytest.raises(ImageValidationError) as webp_disabled:
        validate_image_bytes(webp_bytes, settings=AppSettings(allow_webp=False))
    assert webp_disabled.value.status_code == 415

    webp_enabled = validate_image_bytes(webp_bytes, settings=AppSettings(allow_webp=True))
    assert webp_enabled.image_info.format == "WEBP"


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "5")
    monkeypatch.setenv("MAX_MEGAPIXELS", "12.5")
    monkeypatch.setenv("ALLOW_WEBP", "true")
    monkeypatch.setenv("ALLOWED_FORMATS", "jpeg, png")
    monkeypatch.setenv("PERSIST_UPLOADS", "false")

    cfg = AppSettings.from_env()
    assert cfg.max_file_size_bytes == 5 * 1024 * 1024
    assert cfg.max_pixels == 12_500_000
    assert cfg.effective_allowed_formats == ("JPEG", "PNG", "WEBP")
    assert cfg.persist_uploads is False

    # Invalid float falls back safely to defaults
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "not-a-number")
    cfg_fallback = AppSettings.from_env()
    assert cfg_fallback.max_file_size_mb == pytest.approx(10.0)


def test_fake_png_from_plain_text_utf8_utf16_and_cp1254_explains_reason() -> None:
    # UTF-8 .txt renamed to .png
    with pytest.raises(ImageValidationError) as utf8_exc:
        validate_image_bytes(
            "Merhaba bu bir metin dosyasıdır.\nİkinci satır.".encode("utf-8"),
            filename="sahte.png",
        )
    assert utf8_exc.value.status_code == 400
    assert utf8_exc.value.error_code == ErrorCode.INVALID_IMAGE
    assert "sahte görüntü" in utf8_exc.value.message.lower()
    assert ".png" in utf8_exc.value.message
    assert "düz metin (txt)" in utf8_exc.value.message.lower()
    assert "89 50 4E 47 0D 0A 1A 0A" in (utf8_exc.value.detail or "")
    assert "TXT" in (utf8_exc.value.detail or "")

    # UTF-16 BOM .txt renamed to .png
    with pytest.raises(ImageValidationError) as utf16_exc:
        validate_image_bytes("Merhaba UTF16 metin".encode("utf-16"), filename="notlar.png")
    assert utf16_exc.value.status_code == 400
    assert "UTF-16" in (utf16_exc.value.detail or "")

    # Legacy Windows-1254 Turkish Notepad .txt renamed to .png
    with pytest.raises(ImageValidationError) as cp_exc:
        validate_image_bytes("Merhaba günaydın şeker çiğdem".encode("cp1254"), filename="turkce.png")
    assert cp_exc.value.status_code == 400
    assert "düz metin (txt)" in cp_exc.value.message.lower()


@pytest.mark.parametrize(
    ("payload", "filename", "expected_code"),
    [
        (b"<!DOCTYPE html><html><body>fake</body></html>", "page.png", "HTML"),
        (b'<svg xmlns="http://www.w3.org/2000/svg"></svg>', "vector.png", "SVG"),
        (b'<?xml version="1.0"?><root><a/></root>', "data.png", "XML"),
        (b'{"key": "value", "items": [1, 2]}', "config.png", "JSON"),
        (b"#!/usr/bin/env python3\nprint('hi')\n", "script.png", "SCRIPT"),
        (b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n", "belge.png", "PDF"),
        (b"PK\x03\x04\x14\x00\x00\x00fakezipdata", "arsiv.png", "ZIP/Office"),
        (b"MZ\x90\x00\x03\x00\x00\x00\x04\x00fakeexe", "program.png", "EXE/DLL"),
        (b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00", "video.png", "MP4/MOV/HEIF"),
        (b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00", "ses.png", "WAV"),
        (b"\x00\x01\x02\x03\xfe\xff\x88\x99\xaa\xbb", "unknown.png", "BINARY"),
    ],
)
def test_fake_png_from_various_non_image_formats_reports_real_content(
    payload: bytes,
    filename: str,
    expected_code: str,
) -> None:
    with pytest.raises(ImageValidationError) as exc:
        validate_image_bytes(payload, filename=filename)
    assert exc.value.status_code == 400
    assert exc.value.error_code == ErrorCode.INVALID_IMAGE
    assert expected_code in (exc.value.detail or "")
    assert ".png" in exc.value.message


def test_spoofed_png_header_and_corrupt_header_explain_structural_failure() -> None:
    # Text prefixed with genuine PNG magic bytes
    with pytest.raises(ImageValidationError) as spoof_exc:
        validate_image_bytes(b"\x89PNG\r\n\x1a\nMerhaba sahte icerik", filename="sahte.png")
    assert spoof_exc.value.status_code == 400
    assert "PNG" in spoof_exc.value.message
    assert "header_magic=PNG" in (spoof_exc.value.detail or "")

    # Broken JPEG header with .png extension
    with pytest.raises(ImageValidationError) as mismatch_broken_exc:
        validate_image_bytes(b"\xff\xd8\xff\x00\x00not_real_jpeg", filename="sahte.png")
    assert mismatch_broken_exc.value.status_code == 400
    assert ".png" in mismatch_broken_exc.value.message
    assert "JPEG" in mismatch_broken_exc.value.message


def test_unsupported_real_image_with_fake_extension_explains_mismatch_415() -> None:
    bmp_bytes = _make_image_bytes("BMP", (32, 32))

    with pytest.raises(ImageValidationError) as fake_ext_exc:
        validate_image_bytes(bmp_bytes, filename="sahte.png")
    assert fake_ext_exc.value.status_code == 415
    assert fake_ext_exc.value.error_code == ErrorCode.UNSUPPORTED_MEDIA_TYPE
    assert "sahte uzantılı" in fake_ext_exc.value.message.lower()
    assert ".png" in fake_ext_exc.value.message
    assert "BMP" in fake_ext_exc.value.message
    assert "declared_extension=.png" in (fake_ext_exc.value.detail or "")

    with pytest.raises(ImageValidationError) as real_ext_exc:
        validate_image_bytes(bmp_bytes, filename="normal.bmp")
    assert real_ext_exc.value.status_code == 415
    assert "sahte uzantılı" not in real_ext_exc.value.message.lower()


def test_valid_jpeg_renamed_as_png_emits_extension_mismatch_warning() -> None:
    jpeg_bytes = _make_image_bytes("JPEG", (64, 48))

    mismatched = validate_image_bytes(jpeg_bytes, filename="gizli.png")
    assert mismatched.image_info.format == "JPEG"
    assert len(mismatched.validation_warnings) == 1
    assert ".png" in mismatched.validation_warnings[0]
    assert "JPEG" in mismatched.validation_warnings[0]
    assert "FF D8 FF" in mismatched.validation_warnings[0]

    matched = validate_image_bytes(jpeg_bytes, filename="normal.jpg")
    assert matched.validation_warnings == ()
