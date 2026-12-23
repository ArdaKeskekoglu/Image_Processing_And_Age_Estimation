"""Phase 4 API resilience, privacy headers, crowded-scene stub integration, and UI contract tests (P4-K1)."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from backend.app.main import create_app
from backend.app.registry import ServiceRegistry
from backend.app.services import AnalysisService
from backend.schemas.analysis import (
    AgeEstimate,
    AIModelResult,
    AnalysisResponse,
    ClassicalFinding,
    ClassicalResult,
    ErrorCode,
    ErrorResponse,
    ImageInfo,
    MetadataTagState,
    ModuleStatus,
    PersonResult,
)
from backend.schemas.interfaces import PersonAgeOutput


def _make_img(fmt: str, size: tuple[int, int] = (400, 300), png_text: dict[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=(95, 115, 135))
    if fmt == "PNG" and png_text:
        info = PngImagePlugin.PngInfo()
        for k, v in png_text.items():
            info.add_text(k, v)
        img.save(buf, format="PNG", pnginfo=info)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def test_missing_file_field_returns_clean_400_error_response() -> None:
    client = TestClient(create_app())
    resp = client.post("/api/analyze")
    assert resp.status_code == 400
    err = ErrorResponse.model_validate(resp.json())
    assert err.error_code == ErrorCode.INVALID_IMAGE
    assert resp.headers.get("Cache-Control") == "no-store"
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Request-Id")


def test_request_id_and_security_headers() -> None:
    client = TestClient(create_app())

    # Safe custom request id preserved
    ok_resp = client.get("/health", headers={"X-Request-Id": "demo-req-42"})
    assert ok_resp.status_code == 200
    assert ok_resp.headers["X-Request-Id"] == "demo-req-42"
    assert ok_resp.headers["X-Content-Type-Options"] == "nosniff"

    # Unsafe request id rejected and replaced with clean server-generated id
    unsafe_resp = client.get("/health", headers={"X-Request-Id": "bad id with spaces; <script>"})
    assert unsafe_resp.headers["X-Request-Id"] != "bad id with spaces; <script>"
    assert len(unsafe_resp.headers["X-Request-Id"]) == 16

    # Analyze endpoint enforces no-store privacy header and X-Analysis-Id correlation
    analyze_resp = client.post(
        "/api/analyze",
        files={"file": ("check.png", _make_img("PNG", (64, 64)), "image/png")},
    )
    assert analyze_resp.status_code == 200
    assert analyze_resp.headers["Cache-Control"] == "no-store"
    assert analyze_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert analyze_resp.headers["X-Analysis-Id"] == analyze_resp.json()["analysis_id"]

    # Declared Content-Length wildly exceeding limit fails fast with 413
    fast_413 = client.post(
        "/api/analyze",
        files={"file": ("tiny.png", _make_img("PNG", (16, 16)), "image/png")},
        headers={"Content-Length": str(50 * 1024 * 1024)},
    )
    assert fast_413.status_code == 413
    assert ErrorResponse.model_validate(fast_413.json()).error_code == ErrorCode.FILE_TOO_LARGE


def test_crowded_scene_and_partial_ai_failure_integration_stub() -> None:
    """5-person scene (mixed visible & non-visible faces) + partial AI failure + classical + real metadata."""

    class _ClassicalStub:
        algorithm_name = "ORB"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
            return ClassicalResult(
                status=ModuleStatus.OK,
                algorithm="ORB",
                keypoint_count=320,
                match_count=34,
                findings=[
                    ClassicalFinding(
                        description="Stub kopya bölge eşleşmesi",
                        bbox=(10.0, 15.0, 90.0, 95.0),
                        match_count=34,
                        confidence=0.81,
                    )
                ],
            )

    class _FailAI:
        model_name = "xception_stub"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
            raise RuntimeError("inference backend error")

    class _OkAI:
        model_name = "vit_stub"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
            return AIModelResult(
                name=self.model_name,
                status=ModuleStatus.OK,
                score=0.62,
                label="elevated_signal",
                threshold=0.5,
            )

    class _CrowdedPersonStub:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
            persons = [
                PersonResult(
                    id=1,
                    bbox=(10.0, 20.0, 75.0, 260.0),
                    detection_score=0.95,
                    age_estimate=AgeEstimate(estimated_age=26.0, range_min=22, range_max=30),
                    age_status=ModuleStatus.OK,
                    face_bbox=(25.0, 30.0, 60.0, 70.0),
                ),
                PersonResult(
                    id=2,
                    bbox=(85.0, 25.0, 150.0, 265.0),
                    detection_score=0.91,
                    age_estimate=None,
                    age_status=ModuleStatus.UNAVAILABLE,
                    face_bbox=None,
                ),
                PersonResult(
                    id=3,
                    bbox=(160.0, 20.0, 225.0, 255.0),
                    detection_score=0.89,
                    age_estimate=AgeEstimate(estimated_age=41.0, range_min=36, range_max=46),
                    age_status=ModuleStatus.OK,
                    face_bbox=(175.0, 35.0, 210.0, 75.0),
                ),
                PersonResult(
                    id=4,
                    bbox=(235.0, 30.0, 305.0, 270.0),
                    detection_score=0.84,
                    age_estimate=None,
                    age_status=ModuleStatus.UNCERTAIN,
                    face_bbox=None,
                ),
                PersonResult(
                    id=5,
                    bbox=(315.0, 20.0, 390.0, 280.0),
                    detection_score=0.82,
                    age_estimate=AgeEstimate(range_min=30, range_max=38),
                    age_status=ModuleStatus.OK,
                    face_bbox=(335.0, 35.0, 370.0, 75.0),
                ),
            ]
            return PersonAgeOutput(status=ModuleStatus.OK, persons=persons, person_count=5)

    registry = ServiceRegistry.build(
        classical_analyzer=_ClassicalStub(),
        ai_analyzers=[_FailAI(), _OkAI()],
        person_age_analyzer=_CrowdedPersonStub(),
    )
    client = TestClient(create_app(analysis_service=AnalysisService(registry=registry)))

    payload = _make_img("PNG", (400, 300), png_text={"Software": "Adobe Firefly"})
    resp = client.post("/api/analyze", files={"file": ("crowd.png", payload, "image/png")})
    assert resp.status_code == 200

    parsed = AnalysisResponse.model_validate(resp.json())
    assert parsed.metadata.tag_state == MetadataTagState.FOUND
    assert parsed.classical.status == ModuleStatus.OK
    assert parsed.ai_models[0].status == ModuleStatus.ERROR
    assert parsed.ai_models[1].status == ModuleStatus.OK
    assert parsed.person_count == 5
    assert sum(1 for p in parsed.persons if p.age_estimate is not None) == 3
    assert sum(1 for p in parsed.persons if p.age_estimate is None) == 2


def test_sequential_requests_stay_isolated_and_do_not_persist_uploads() -> None:
    client = TestClient(create_app())
    uploads_dir = Path("uploads")
    had_uploads = uploads_dir.exists()

    ids: set[str] = set()
    for name, fmt, mime in (
        ("a.jpg", "JPEG", "image/jpeg"),
        ("b.png", "PNG", "image/png"),
        ("c.gif", "GIF", "image/gif"),
    ):
        resp = client.post("/api/analyze", files={"file": (name, _make_img(fmt, (64, 64)), mime)})
        assert resp.status_code == 200
        parsed = AnalysisResponse.model_validate(resp.json())
        assert parsed.image_info.format == fmt
        ids.add(parsed.analysis_id)

    assert len(ids) == 3
    if not had_uploads:
        assert not uploads_dir.exists()


def test_frontend_html_contains_phase4_responsive_and_resilience_controls() -> None:
    client = TestClient(create_app())
    html = client.get("/").text
    for expected_marker in (
        'name="viewport"',
        'id="refreshStatusBtn"',
        'id="cancelBtn"',
        'id="retryBtn"',
        'id="loadingTimer"',
        'id="sizeWarningNotice"',
        'id="classicalCanvas"',
        'id="personCanvas"',
        'id="rawJsonDetails"',
        'id="downloadJsonBtn"',
        'id="reportSection"',
        'id="detailSection"',
        'id="systemSection"',
        'class="error-detail" id="errorDetail"',
        "kesin gerçeklik, kimlik veya yaş kanıtı değildir",
    ):
        assert expected_marker in html

    # Legal disclaimer lives solely in the footer (not repeated between cards)
    footer_start = html.index("<footer")
    footer_end = html.index("</footer>", footer_start)
    footer_html = html[footer_start:footer_end]
    disclaimer_text = "Sonuçlar kesin gerçeklik, kimlik veya yaş kanıtı değildir."
    assert disclaimer_text in footer_html
    assert html.count(disclaimer_text) == 1
