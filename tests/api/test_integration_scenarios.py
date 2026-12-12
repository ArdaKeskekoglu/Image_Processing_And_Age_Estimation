"""Phase 3 API integration, module status, and contract-violation isolation tests (P3-K1).

Note: K2 (forgery) and K3 (person_age) services are represented by explicit
test stubs here because their production modules are not merged into main yet.
"""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from backend.app.main import create_app
from backend.app.registry import ModulesStatusResponse, ServiceRegistry
from backend.app.services import AnalysisService
from backend.schemas.analysis import (
    AgeEstimate,
    AIModelResult,
    AnalysisResponse,
    ClassicalFinding,
    ClassicalResult,
    ImageInfo,
    MetadataTagState,
    ModuleStatus,
    PersonResult,
)
from backend.schemas.interfaces import PersonAgeOutput


def _make_ai_tagged_png(size: tuple[int, int] = (320, 240)) -> bytes:
    buf = io.BytesIO()
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Software", "ComfyUI Test Fixture")
    Image.new("RGB", size, color=(60, 120, 180)).save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _missing_optional_modules(name: str):
    raise ModuleNotFoundError(name=name)


def test_get_modules_default_phase3_status() -> None:
    # Isolate mock-fallback API contract test from optional K2/K3 packages present in repo
    registry = ServiceRegistry.build(module_importer=_missing_optional_modules)
    client = TestClient(create_app(analysis_service=AnalysisService(registry=registry)))
    resp = client.get("/api/modules")
    assert resp.status_code == 200
    parsed = ModulesStatusResponse.model_validate(resp.json())
    assert parsed.overall_status == "ok"
    assert parsed.has_mock_modules is True

    by_key = {m.key: m for m in parsed.modules}
    assert by_key["validation"].mode == "real"
    assert by_key["metadata"].mode == "real"
    assert by_key["classical"].mode == "mock"
    assert by_key["ai_models"].mode == "mock"
    assert by_key["person_age"].mode == "mock"


def test_six_us_end_to_end_integration_with_k2_k3_stubs() -> None:
    class _ClassicalStub:
        algorithm_name = "SIFT"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
            return ClassicalResult(
                status=ModuleStatus.OK,
                algorithm="SIFT",
                keypoint_count=180,
                match_count=22,
                findings=[
                    ClassicalFinding(
                        description="Test stub kopya bölge eşleşmesi",
                        bbox=(20.0, 20.0, 120.0, 110.0),
                        match_count=22,
                        confidence=0.77,
                    )
                ],
                message="K2 entegrasyon test stub sonucu.",
            )

    class _AIStub:
        def __init__(self, model_name: str, score: float, label: str) -> None:
            self.model_name = model_name
            self._score = score
            self._label = label

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
            return AIModelResult(
                name=self.model_name,
                status=ModuleStatus.OK,
                score=self._score,
                label=self._label,
                threshold=0.5,
                score_meaning="Test stub skoru (gerçek model değil).",
                model_version="stub-1.0",
            )

    class _PersonAgeStub:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
            return PersonAgeOutput(
                status=ModuleStatus.OK,
                person_count=2,
                persons=[
                    PersonResult(
                        id=1,
                        bbox=(10.0, 20.0, 140.0, 220.0),
                        detection_score=0.94,
                        age_estimate=AgeEstimate(estimated_age=29.0, range_min=25, range_max=33),
                        age_status=ModuleStatus.OK,
                        face_bbox=(45.0, 35.0, 105.0, 105.0),
                    ),
                    PersonResult(
                        id=2,
                        bbox=(170.0, 30.0, 290.0, 230.0),
                        detection_score=0.86,
                        age_estimate=None,
                        age_status=ModuleStatus.UNAVAILABLE,
                        face_bbox=None,
                    ),
                ],
            )

    registry = ServiceRegistry.build(
        classical_analyzer=_ClassicalStub(),
        ai_analyzers=[_AIStub("cnn_stub", 0.68, "elevated_signal"), _AIStub("vit_stub", 0.41, "low_signal")],
        person_age_analyzer=_PersonAgeStub(),
    )
    service = AnalysisService(registry=registry)
    client = TestClient(create_app(analysis_service=service))

    # Modules endpoint shows all 5 modules real/ok
    mod_resp = ModulesStatusResponse.model_validate(client.get("/api/modules").json())
    assert mod_resp.has_mock_modules is False
    assert mod_resp.overall_status == "ok"

    # Full analyze response validates all 6 US fields
    resp = client.post(
        "/api/analyze",
        files={"file": ("scene.png", _make_ai_tagged_png((320, 240)), "image/png")},
    )
    assert resp.status_code == 200
    data = AnalysisResponse.model_validate(resp.json())
    assert data.metadata.tag_state == MetadataTagState.FOUND
    assert data.classical.status == ModuleStatus.OK
    assert data.classical.findings[0].bbox == (20.0, 20.0, 120.0, 110.0)
    assert [m.name for m in data.ai_models] == ["cnn_stub", "vit_stub"]
    assert data.person_count == 2
    assert data.persons[0].face_bbox == (45.0, 35.0, 105.0, 105.0)
    assert data.persons[0].age_estimate is not None
    assert data.persons[1].age_estimate is None
    assert data.persons[1].age_status == ModuleStatus.UNAVAILABLE


def test_contract_violation_from_k2_or_k3_is_isolated_instead_of_500() -> None:
    """Out-of-bounds boxes or bad return types from K2/K3 must never trigger HTTP 500."""

    class _OutOfBoundsClassical:
        algorithm_name = "ORB"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
            return ClassicalResult(
                status=ModuleStatus.OK,
                algorithm="ORB",
                findings=[ClassicalFinding(description="Taşan kutu", bbox=(0.0, 0.0, 9999.0, 100.0))],
            )

    class _WrongTypeAI:
        model_name = "bad_ai"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo):
            return {"not": "an AIModelResult"}

    class _WorkingAI:
        model_name = "good_ai"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
            return AIModelResult(name="good_ai", status=ModuleStatus.OK, score=0.33, label="ok")

    class _OutOfBoundsPerson:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
            return PersonAgeOutput(
                status=ModuleStatus.OK,
                person_count=1,
                persons=[
                    PersonResult(
                        id=1,
                        bbox=(10.0, 10.0, 100.0, 100.0),
                        detection_score=0.9,
                        age_estimate=None,
                        age_status=ModuleStatus.UNAVAILABLE,
                        face_bbox=(10.0, 10.0, 9999.0, 100.0),
                    )
                ],
            )

    service = AnalysisService(
        classical_analyzer=_OutOfBoundsClassical(),
        ai_analyzers=[_WrongTypeAI(), _WorkingAI()],
        person_age_analyzer=_OutOfBoundsPerson(),
    )
    client = TestClient(create_app(analysis_service=service))

    resp = client.post(
        "/api/analyze",
        files={"file": ("scene.png", _make_ai_tagged_png((160, 120)), "image/png")},
    )
    assert resp.status_code == 200
    data = AnalysisResponse.model_validate(resp.json())

    # K1 metadata and working AI model preserved
    assert data.metadata.status == ModuleStatus.OK
    assert data.metadata.tag_state == MetadataTagState.FOUND
    assert data.ai_models[1].name == "good_ai"
    assert data.ai_models[1].status == ModuleStatus.OK

    # Contract-violating modules cleanly isolated as ERROR
    assert data.classical.status == ModuleStatus.ERROR
    assert data.ai_models[0].status == ModuleStatus.ERROR
    assert data.person_count is None
    assert data.person_detection_status == ModuleStatus.ERROR
