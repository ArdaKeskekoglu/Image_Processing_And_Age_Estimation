"""Phase 2 (P2-K2) injected API integration & US-02 STD tests with real SIFT service.

Connects the real K2 SIFT analyzer to K1's FastAPI + ServiceRegistry + AnalysisService
via dependency injection WITHOUT modifying any K1 code or breaking default mock tests.
"""

from __future__ import annotations

import io
import time

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.config import AppSettings
from backend.app.main import create_app
from backend.app.registry import ModulesStatusResponse, ServiceRegistry
from backend.app.services import AnalysisService
from backend.forgery.classical_sift import create_classical_analyzer
from backend.schemas.analysis import AnalysisResponse, ClassicalResult, ImageInfo, ModuleStatus


def _missing_other_modules(name: str):
    raise ModuleNotFoundError(name=name)


def _build_k2_injected_client(
    *,
    classical_analyzer=None,
    timeout_seconds: float = 30.0,
) -> TestClient:
    analyzer = classical_analyzer if classical_analyzer is not None else create_classical_analyzer()
    # Keep K2 classical API tests deterministic and independent of K3 package presence/weights
    registry = ServiceRegistry.build(
        module_importer=_missing_other_modules,
        classical_analyzer=analyzer,
    )
    settings = AppSettings(module_timeout_seconds=timeout_seconds)
    service = AnalysisService(settings=settings, registry=registry)
    return TestClient(create_app(settings=settings, analysis_service=service))


def _make_copy_move_png_bytes(width: int = 640, height: int = 480) -> bytes:
    rng = np.random.default_rng(707)
    arr = rng.integers(35, 220, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    src_box = (40, 50, 200, 210)
    for i in range(14):
        px = int(rng.integers(50, 180))
        py = int(rng.integers(60, 190))
        col = tuple(int(c) for c in rng.integers(10, 250, size=3))
        draw.rectangle((px, py, px + 14, py + 14), fill=col, outline=(255, 255, 255))
    draw.line((48, 200, 192, 58), fill=(250, 20, 20), width=3)
    img.paste(img.crop(src_box), (390, 230))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_clean_jpeg_bytes(width: int = 640, height: int = 480) -> bytes:
    rng = np.random.default_rng(808)
    arr = rng.integers(35, 220, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    for i in range(30):
        cx = int(rng.integers(25, width - 25))
        cy = int(rng.integers(25, height - 25))
        col = tuple(int(c) for c in rng.integers(0, 255, size=3))
        draw.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), fill=col, outline=(10, 10, 10))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_api_modules_reports_real_classical_k2_and_mock_remaining() -> None:
    client = _build_k2_injected_client()

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["modules"]["classical"] == "ok"

    mod_resp = client.get("/api/modules")
    assert mod_resp.status_code == 200
    parsed = ModulesStatusResponse.model_validate(mod_resp.json())
    by_key = {m.key: m for m in parsed.modules}

    assert by_key["classical"].mode == "real"
    assert by_key["classical"].status == ModuleStatus.OK
    assert "SIFT" in (by_key["classical"].detail or "")
    # AI models (Faz 3) and K3 remain transparently mock in isolated K2 classical test
    assert by_key["ai_models"].mode == "mock"
    assert by_key["person_age"].mode == "mock"


def test_api_modules_with_injected_k2_classical_and_real_k3_discovery() -> None:
    registry = ServiceRegistry.build(classical_analyzer=create_classical_analyzer())
    client = TestClient(create_app(analysis_service=AnalysisService(registry=registry)))
    parsed = ModulesStatusResponse.model_validate(client.get("/api/modules").json())
    by_key = {m.key: m for m in parsed.modules}

    assert by_key["classical"].mode == "real"
    assert by_key["person_age"].mode == "real"
    assert by_key["ai_models"].mode == "mock"


def test_std_us02_api_copy_move_positive_real_sift_no_mock() -> None:
    client = _build_k2_injected_client()
    resp = client.post(
        "/api/analyze",
        files={"file": ("copy_move.png", _make_copy_move_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    assert "X-Analysis-Id" in resp.headers
    data = AnalysisResponse.model_validate(resp.json())

    assert data.classical.status == ModuleStatus.OK
    assert data.classical.algorithm == "SIFT"
    assert data.classical.keypoint_count is not None and data.classical.keypoint_count >= 50
    assert data.classical.match_count is not None and data.classical.match_count >= 8
    assert len(data.classical.findings) >= 2
    for finding in data.classical.findings:
        assert finding.bbox is not None
        x1, y1, x2, y2 = finding.bbox
        assert 0.0 <= x1 < x2 <= data.image_info.width
        assert 0.0 <= y1 < y2 <= data.image_info.height

    # Confirm real SIFT result (not mock) and metadata still succeeded
    assert data.classical.error_detail is None
    assert data.metadata.status == ModuleStatus.OK
    mock_warnings = [w for w in data.warnings if "mock yer tutucu" in w.lower()]
    assert mock_warnings and "classical" not in mock_warnings[0]


def test_std_us02_api_clean_and_low_texture_and_gif_first_frame() -> None:
    client = _build_k2_injected_client()

    # Clean image -> ok, no copy-move findings
    clean_resp = client.post(
        "/api/analyze",
        files={"file": ("clean.jpg", _make_clean_jpeg_bytes(), "image/jpeg")},
    )
    assert clean_resp.status_code == 200
    clean_data = AnalysisResponse.model_validate(clean_resp.json())
    assert clean_data.classical.status == ModuleStatus.OK
    assert clean_data.classical.findings == []

    # Flat low-texture image -> uncertain
    flat_buf = io.BytesIO()
    Image.new("RGB", (320, 240), color=(140, 140, 140)).save(flat_buf, format="PNG")
    flat_resp = client.post(
        "/api/analyze",
        files={"file": ("flat.png", flat_buf.getvalue(), "image/png")},
    )
    assert flat_resp.status_code == 200
    flat_data = AnalysisResponse.model_validate(flat_resp.json())
    assert flat_data.classical.status == ModuleStatus.UNCERTAIN
    assert flat_data.classical.findings == []

    # Animated GIF -> first frame analyzed (flat frame 0 -> uncertain + GIF policy warning)
    f0 = Image.new("RGB", (320, 240), color=(100, 100, 100))
    f1 = Image.open(io.BytesIO(_make_copy_move_png_bytes(320, 240)))
    gif_buf = io.BytesIO()
    f0.save(gif_buf, format="GIF", save_all=True, append_images=[f1], duration=80, loop=0)
    gif_resp = client.post(
        "/api/analyze",
        files={"file": ("anim.gif", gif_buf.getvalue(), "image/gif")},
    )
    assert gif_resp.status_code == 200
    gif_data = AnalysisResponse.model_validate(gif_resp.json())
    assert gif_data.image_info.frame_analyzed == 0
    assert gif_data.classical.status == ModuleStatus.UNCERTAIN


def test_api_classical_failure_and_timeout_isolated_from_metadata() -> None:
    class _CrashingClassical:
        algorithm_name = "SIFT"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
            raise RuntimeError("simulated sift crash")

    crash_client = _build_k2_injected_client(classical_analyzer=_CrashingClassical())
    resp = crash_client.post(
        "/api/analyze",
        files={"file": ("clean.jpg", _make_clean_jpeg_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 200
    data = AnalysisResponse.model_validate(resp.json())
    assert data.classical.status == ModuleStatus.ERROR
    assert data.metadata.status == ModuleStatus.OK

    class _SlowClassical:
        algorithm_name = "SIFT"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
            time.sleep(0.4)
            return ClassicalResult(status=ModuleStatus.OK, algorithm="SIFT", findings=[])

    timeout_client = _build_k2_injected_client(
        classical_analyzer=_SlowClassical(),
        timeout_seconds=0.05,
    )
    t_resp = timeout_client.post(
        "/api/analyze",
        files={"file": ("clean.jpg", _make_clean_jpeg_bytes(), "image/jpeg")},
    )
    assert t_resp.status_code == 200
    t_data = AnalysisResponse.model_validate(t_resp.json())
    assert t_data.classical.status == ModuleStatus.ERROR
    assert t_data.classical.error_detail == "TimeoutError"
    assert t_data.metadata.status == ModuleStatus.OK
