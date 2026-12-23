"""API endpoint tests covering GET /health, GET /, and POST /api/analyze (US-01 / T01–T04)."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from backend.app.config import AppSettings
from backend.app.main import create_app
from backend.app.registry import ServiceRegistry
from backend.app.services import AnalysisService
from backend.schemas.analysis import (
    AnalysisResponse,
    ErrorCode,
    ErrorResponse,
    HealthResponse,
    MetadataTagState,
    ModuleStatus,
)


def _make_bytes(fmt: str, size: tuple[int, int] = (80, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(70, 110, 150)).save(buf, format=fmt)
    return buf.getvalue()


def _make_animated_gif(size: tuple[int, int] = (48, 48)) -> bytes:
    buf = io.BytesIO()
    f1 = Image.new("RGB", size, color=(10, 20, 30))
    f2 = Image.new("RGB", size, color=(200, 100, 50))
    f1.save(buf, format="GIF", save_all=True, append_images=[f2], duration=80, loop=0)
    return buf.getvalue()


def test_health_and_frontend_routes() -> None:
    app = create_app()
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = HealthResponse.model_validate(health_resp.json())
    assert health.status == "ok"
    assert health.modules["validation"] == "ok"
    assert health.modules["metadata"] == "ok"

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "Görüntü Doğrulama ve Yaş Tahmini" in index_resp.text
    assert "Analizi Başlat" in index_resp.text

    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_t01_valid_jpeg_upload_and_no_disk_persistence() -> None:
    app = create_app()
    client = TestClient(app)
    uploads_dir = Path("uploads")
    had_uploads_dir = uploads_dir.exists()

    modules_resp = client.get("/api/modules")
    assert modules_resp.status_code == 200
    has_mock_modules = any(m["mode"] == "mock" for m in modules_resp.json()["modules"])

    resp = client.post(
        "/api/analyze",
        files={"file": ("sample.jpg", _make_bytes("JPEG", (100, 80)), "image/jpeg")},
    )
    assert resp.status_code == 200
    parsed = AnalysisResponse.model_validate(resp.json())
    assert parsed.image_info.format == "JPEG"
    assert parsed.image_info.width == 100
    assert parsed.image_info.height == 80
    if has_mock_modules:
        assert any("mock" in w.lower() for w in parsed.warnings)
    else:
        assert not any("mock" in w.lower() for w in parsed.warnings)

    # Verify mock warning IS emitted when optional K2/K3 modules are unavailable
    def _missing_optional(name: str):
        raise ModuleNotFoundError(name=name)

    mock_registry = ServiceRegistry.build(module_importer=_missing_optional)
    mock_client = TestClient(create_app(analysis_service=AnalysisService(registry=mock_registry)))
    mock_resp = mock_client.post(
        "/api/analyze",
        files={"file": ("sample.jpg", _make_bytes("JPEG", (100, 80)), "image/jpeg")},
    )
    assert mock_resp.status_code == 200
    mock_parsed = AnalysisResponse.model_validate(mock_resp.json())
    assert any("mock" in w.lower() for w in mock_parsed.warnings)

    if not had_uploads_dir:
        assert not uploads_dir.exists()


def test_t02_valid_png_and_gif_first_frame_policy() -> None:
    app = create_app()
    client = TestClient(app)

    png_resp = client.post(
        "/api/analyze",
        files={"file": ("sample.png", _make_bytes("PNG", (64, 64)), "image/png")},
    )
    assert png_resp.status_code == 200
    png_data = AnalysisResponse.model_validate(png_resp.json())
    assert png_data.image_info.format == "PNG"
    assert png_data.image_info.is_animated is False

    gif_resp = client.post(
        "/api/analyze",
        files={"file": ("anim.gif", _make_animated_gif((48, 48)), "image/gif")},
    )
    assert gif_resp.status_code == 200
    gif_data = AnalysisResponse.model_validate(gif_resp.json())
    assert gif_data.image_info.format == "GIF"
    assert gif_data.image_info.is_animated is True
    assert gif_data.image_info.frame_analyzed == 0
    assert gif_data.image_info.frame_policy_note is not None
    assert gif_data.image_info.frame_policy_note in gif_data.warnings


def test_t03_corrupt_jpeg_and_fake_extension_return_400() -> None:
    app = create_app()
    client = TestClient(app)

    fake_resp = client.post(
        "/api/analyze",
        files={"file": ("fake.jpg", b"not actually a jpeg", "image/jpeg")},
    )
    assert fake_resp.status_code == 400
    err = ErrorResponse.model_validate(fake_resp.json())
    assert err.error_code == ErrorCode.INVALID_IMAGE

    good_jpeg = _make_bytes("JPEG", (128, 128))
    corrupt_resp = client.post(
        "/api/analyze",
        files={"file": ("broken.jpg", good_jpeg[: len(good_jpeg) // 2], "image/jpeg")},
    )
    assert corrupt_resp.status_code == 400
    err2 = ErrorResponse.model_validate(corrupt_resp.json())
    assert err2.error_code == ErrorCode.INVALID_IMAGE


def test_t04_oversized_file_and_megapixels_return_413() -> None:
    # Tight 1 KB byte limit for fast deterministic 413 test
    small_limit_cfg = AppSettings(max_file_size_mb=1 / 1024)
    app = create_app(settings=small_limit_cfg)
    client = TestClient(app)

    resp = client.post(
        "/api/analyze",
        files={"file": ("big.png", b"\x89PNG" + b"0" * 2048, "image/png")},
    )
    assert resp.status_code == 413
    err = ErrorResponse.model_validate(resp.json())
    assert err.error_code == ErrorCode.FILE_TOO_LARGE

    # Tight megapixel limit test (100x100 = 0.01 MP > 0.005 MP)
    mp_cfg = AppSettings(max_megapixels=0.005)
    app_mp = create_app(settings=mp_cfg)
    client_mp = TestClient(app_mp)

    mp_resp = client_mp.post(
        "/api/analyze",
        files={"file": ("dense.png", _make_bytes("PNG", (100, 100)), "image/png")},
    )
    assert mp_resp.status_code == 413
    err_mp = ErrorResponse.model_validate(mp_resp.json())
    assert err_mp.error_code == ErrorCode.IMAGE_RESOLUTION_EXCEEDED


def test_unsupported_format_returns_415() -> None:
    app = create_app()
    client = TestClient(app)

    resp = client.post(
        "/api/analyze",
        files={"file": ("photo.jpg", _make_bytes("BMP", (32, 32)), "image/jpeg")},
    )
    assert resp.status_code == 415
    err = ErrorResponse.model_validate(resp.json())
    assert err.error_code == ErrorCode.UNSUPPORTED_MEDIA_TYPE


def test_unexpected_internal_error_returns_500_without_leaking_trace() -> None:
    class _BrokenService(AnalysisService):
        def analyze(self, image_bytes: bytes, filename: str | None = None) -> AnalysisResponse:
            raise RuntimeError("sensitive internal secret detail")

    app = create_app(analysis_service=_BrokenService())
    client = TestClient(app, raise_server_exceptions=False)

    resp = client.post(
        "/api/analyze",
        files={"file": ("ok.png", _make_bytes("PNG", (32, 32)), "image/png")},
    )
    assert resp.status_code == 500
    err = ErrorResponse.model_validate(resp.json())
    assert err.error_code == ErrorCode.INTERNAL_ERROR
    assert "sensitive internal secret detail" not in resp.text


def test_t09_metadata_ai_tagged_untagged_and_unreadable_fixtures() -> None:
    app = create_app()
    client = TestClient(app)

    # 1. AI-tagged PNG fixture
    tagged_buf = io.BytesIO()
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Software", "Stable Diffusion WebUI")
    pnginfo.add_text("parameters", "portrait\nSteps: 30, Sampler: DPM++ 2M, CFG scale: 7")
    Image.new("RGB", (64, 64), color=(50, 100, 150)).save(tagged_buf, format="PNG", pnginfo=pnginfo)

    resp_tagged = client.post(
        "/api/analyze",
        files={"file": ("ai_sample.png", tagged_buf.getvalue(), "image/png")},
    )
    assert resp_tagged.status_code == 200
    parsed_tagged = AnalysisResponse.model_validate(resp_tagged.json())
    assert parsed_tagged.metadata.status == ModuleStatus.OK
    assert parsed_tagged.metadata.tag_state == MetadataTagState.FOUND
    assert any(f.field == "Software" and f.is_ai_tag for f in parsed_tagged.metadata.findings)

    # 2. Clean untagged JPEG fixture
    resp_clean = client.post(
        "/api/analyze",
        files={"file": ("clean.jpg", _make_bytes("JPEG", (64, 64)), "image/jpeg")},
    )
    assert resp_clean.status_code == 200
    parsed_clean = AnalysisResponse.model_validate(resp_clean.json())
    assert parsed_clean.metadata.status == ModuleStatus.OK
    assert parsed_clean.metadata.tag_state == MetadataTagState.NOT_FOUND
    assert "kanıt değildir" in (parsed_clean.metadata.message or "").lower()

    # 3. Valid PNG with corrupted XMP block -> isolated unreadable metadata, HTTP 200 preserved
    bad_xmp_buf = io.BytesIO()
    bad_pnginfo = PngImagePlugin.PngInfo()
    bad_pnginfo.add_text("XML:com.adobe.xmp", "<x:xmpmeta><broken></x:xmpmeta>")
    Image.new("RGB", (64, 64), color=(80, 80, 80)).save(bad_xmp_buf, format="PNG", pnginfo=bad_pnginfo)

    resp_unreadable = client.post(
        "/api/analyze",
        files={"file": ("bad_xmp.png", bad_xmp_buf.getvalue(), "image/png")},
    )
    assert resp_unreadable.status_code == 200
    parsed_unreadable = AnalysisResponse.model_validate(resp_unreadable.json())
    assert parsed_unreadable.metadata.status == ModuleStatus.ERROR
    assert parsed_unreadable.metadata.tag_state == MetadataTagState.UNREADABLE
    assert len(parsed_unreadable.ai_models) == 2


def test_fake_txt_as_png_explains_reason_and_jpeg_as_png_warns() -> None:
    client = TestClient(create_app())

    # 1. Plain .txt file renamed to .png -> HTTP 400 explaining TXT content & missing PNG signature
    fake_resp = client.post(
        "/api/analyze",
        files={"file": ("notlar.png", b"Bu dosya aslinda duz metindir.", "image/png")},
    )
    assert fake_resp.status_code == 400
    err = ErrorResponse.model_validate(fake_resp.json())
    assert err.error_code == ErrorCode.INVALID_IMAGE
    assert "sahte görüntü" in err.message.lower()
    assert ".png" in err.message
    assert "düz metin (txt)" in err.message.lower()
    assert "89 50 4E 47 0D 0A 1A 0A" in (err.detail or "")

    # 2. Real JPEG renamed to .png -> HTTP 200 with explicit extension-content mismatch warning
    mismatch_resp = client.post(
        "/api/analyze",
        files={"file": ("gizli.png", _make_bytes("JPEG", (64, 64)), "image/png")},
    )
    assert mismatch_resp.status_code == 200
    parsed = AnalysisResponse.model_validate(mismatch_resp.json())
    assert parsed.image_info.format == "JPEG"
    assert any("uzantı-içerik uyuşmazlığı" in w.lower() and ".png" in w and "JPEG" in w for w in parsed.warnings)

