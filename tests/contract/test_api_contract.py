"""Phase 0 API contract and schema validation tests (P0-K1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.schemas import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    DEFAULT_MAX_MEGAPIXELS,
    SUPPORTED_IMAGE_FORMATS,
    AIForgeryAnalyzer,
    AIModelResult,
    AgeEstimate,
    AnalysisResponse,
    ClassicalFinding,
    ClassicalForgeryAnalyzer,
    ClassicalResult,
    ErrorCode,
    ErrorResponse,
    HealthResponse,
    ImageInfo,
    MetadataAnalyzer,
    MetadataFinding,
    MetadataResult,
    MetadataTagState,
    ModuleStatus,
    PersonAgeAnalyzer,
    PersonAgeOutput,
    PersonResult,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _base_valid_payload() -> dict:
    """Minimal payload matching docs/10-api-sozlesmesi.md line 8."""
    return {
        "analysis_id": "demo",
        "image_info": {"format": "JPEG", "width": 640, "height": 480},
        "metadata": {"status": "ok", "findings": []},
        "classical": {"status": "uncertain", "findings": []},
        "ai_models": [
            {"name": "model_a", "status": "unavailable", "score": None, "label": None},
            {"name": "model_b", "status": "unavailable", "score": None, "label": None},
        ],
        "persons": [],
        "person_count": None,
        "warnings": ["Örnek şema; gerçek analiz değil"],
    }


def test_docs_v0_minimal_example_validates() -> None:
    """Exact minimal JSON example from docs/10-api-sozlesmesi.md must validate cleanly."""
    response = AnalysisResponse.model_validate(_base_valid_payload())
    assert response.analysis_id == "demo"
    assert response.image_info.format == "JPEG"
    assert response.image_info.megapixels == pytest.approx(0.3072)
    assert response.person_count is None
    assert len(response.ai_models) == 2
    assert response.ai_models[0].status == ModuleStatus.UNAVAILABLE


def test_sample_fixture_json_validates() -> None:
    """Full Phase 0 fixture file must strictly adhere to AnalysisResponse contract."""
    fixture_path = FIXTURES_DIR / "sample_analysis_response.json"
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    response = AnalysisResponse.model_validate(raw)

    assert response.metadata.tag_state == MetadataTagState.FOUND
    assert response.person_count == 2
    assert len(response.persons) == 2
    assert response.persons[0].age_estimate is not None
    assert response.persons[0].age_estimate.range_min == 24
    assert response.persons[1].age_estimate is None
    assert response.persons[1].age_status == ModuleStatus.UNAVAILABLE


def test_gif_first_frame_policy_fields() -> None:
    """GIF images can record first-frame analysis policy explicitly in image_info."""
    payload = _base_valid_payload()
    payload["image_info"] = {
        "format": "GIF",
        "width": 320,
        "height": 240,
        "is_animated": True,
        "frame_analyzed": 0,
        "frame_policy_note": "GIF görüntülerde yalnızca ilk kare (kare 0) analiz edilir.",
    }
    response = AnalysisResponse.model_validate(payload)
    assert response.image_info.is_animated is True
    assert response.image_info.frame_analyzed == 0
    assert response.image_info.frame_policy_note is not None


def test_partial_module_failure_isolation() -> None:
    """Failure in one AI model or person detection must not discard other module results."""
    payload = _base_valid_payload()
    payload["metadata"] = {
        "status": "ok",
        "tag_state": "not_found",
        "findings": [],
        "message": "AI etiketi bulunamadı (gerçeklik kanıtı değildir).",
    }
    payload["classical"] = {
        "status": "ok",
        "algorithm": "ORB",
        "keypoint_count": 210,
        "match_count": 28,
        "findings": [
            {
                "description": "Kopyalanmış bölge şüphesi (örnek kontrat testi)",
                "bbox": [10.0, 20.0, 150.0, 160.0],
                "match_count": 28,
                "confidence": 0.72,
            }
        ],
    }
    payload["ai_models"] = [
        {"name": "cnn_model", "status": "error", "score": None, "label": None, "error_detail": "Timeout"},
        {"name": "vit_model", "status": "ok", "score": 0.64, "label": "uncertain_synthetic"},
    ]
    payload["persons"] = []
    payload["person_count"] = None
    payload["person_detection_status"] = "error"

    response = AnalysisResponse.model_validate(payload)
    assert response.ai_models[0].status == ModuleStatus.ERROR
    assert response.ai_models[1].status == ModuleStatus.OK
    assert response.ai_models[1].score == pytest.approx(0.64)
    assert response.person_count is None
    assert response.person_detection_status == ModuleStatus.ERROR


def test_person_count_zero_vs_null_semantics() -> None:
    """Zero detected persons (ok) is distinct from failed person detection (null)."""
    zero_payload = _base_valid_payload()
    zero_payload["persons"] = []
    zero_payload["person_count"] = 0
    zero_payload["person_detection_status"] = "ok"
    zero_resp = AnalysisResponse.model_validate(zero_payload)
    assert zero_resp.person_count == 0

    # Failed person detection must NOT report person_count=0
    bad_failed = _base_valid_payload()
    bad_failed["persons"] = []
    bad_failed["person_count"] = 0
    bad_failed["person_detection_status"] = "error"
    with pytest.raises(ValidationError, match="person_count must be None"):
        AnalysisResponse.model_validate(bad_failed)

    # Non-empty persons list with person_count=None is invalid
    bad_mismatch = _base_valid_payload()
    bad_mismatch["person_count"] = None
    bad_mismatch["persons"] = [
        {
            "id": 1,
            "bbox": [10.0, 10.0, 100.0, 200.0],
            "detection_score": 0.9,
            "age_estimate": None,
            "age_status": "unavailable",
        }
    ]
    with pytest.raises(ValidationError, match="persons must be empty"):
        AnalysisResponse.model_validate(bad_mismatch)


def test_person_bbox_bounds_and_duplicate_id_rejected() -> None:
    """Bounding boxes must stay within original image pixel bounds and have unique IDs."""
    out_of_bounds = _base_valid_payload()
    out_of_bounds["person_count"] = 1
    out_of_bounds["persons"] = [
        {
            "id": 1,
            "bbox": [10.0, 10.0, 700.0, 200.0],  # width is 640
            "detection_score": 0.9,
            "age_estimate": None,
            "age_status": "unavailable",
        }
    ]
    with pytest.raises(ValidationError, match="exceeds image bounds"):
        AnalysisResponse.model_validate(out_of_bounds)

    duplicate_ids = _base_valid_payload()
    duplicate_ids["person_count"] = 2
    duplicate_ids["persons"] = [
        {
            "id": 1,
            "bbox": [10.0, 10.0, 100.0, 200.0],
            "detection_score": 0.9,
            "age_estimate": None,
            "age_status": "unavailable",
        },
        {
            "id": 1,
            "bbox": [120.0, 10.0, 220.0, 200.0],
            "detection_score": 0.85,
            "age_estimate": None,
            "age_status": "unavailable",
        },
    ]
    with pytest.raises(ValidationError, match="Duplicate person id"):
        AnalysisResponse.model_validate(duplicate_ids)


def test_metadata_tag_state_invariants() -> None:
    """Metadata tag_state must properly distinguish found, not_found, and unreadable."""
    # found requires at least one finding with is_ai_tag=True
    with pytest.raises(ValidationError, match="is_ai_tag=True"):
        MetadataResult(status=ModuleStatus.OK, tag_state=MetadataTagState.FOUND, findings=[])

    # unreadable cannot be paired with status=ok
    with pytest.raises(ValidationError, match="cannot be paired with status='ok'"):
        MetadataResult(status=ModuleStatus.OK, tag_state=MetadataTagState.UNREADABLE, findings=[])

    unreadable = MetadataResult(
        status=ModuleStatus.ERROR,
        tag_state=MetadataTagState.UNREADABLE,
        findings=[],
        error_detail="EXIF başlığı ayrıştırılamadı.",
    )
    assert unreadable.tag_state == MetadataTagState.UNREADABLE

    found = MetadataResult(
        status=ModuleStatus.OK,
        tag_state=MetadataTagState.FOUND,
        findings=[MetadataFinding(source="PNG_TEXT", field="parameters", value="Steps: 20", is_ai_tag=True)],
    )
    assert found.findings[0].is_ai_tag is True


def test_ai_model_error_cannot_include_score_or_label() -> None:
    """Unavailable/error AI models must not emit misleading score or label."""
    with pytest.raises(ValidationError, match="score=None and label=None"):
        AIModelResult(name="model_a", status=ModuleStatus.ERROR, score=0.5, label="fake")


def test_age_estimate_and_person_age_invariants() -> None:
    """AgeEstimate must require valid range/point; error/unavailable person cannot carry age."""
    with pytest.raises(ValidationError, match="requires estimated_age"):
        AgeEstimate()

    with pytest.raises(ValidationError, match="range_min must be less than or equal"):
        AgeEstimate(range_min=40, range_max=20)

    with pytest.raises(ValidationError, match="age_estimate must be None"):
        PersonResult(
            id=1,
            bbox=(10.0, 10.0, 100.0, 200.0),
            detection_score=0.95,
            age_estimate=AgeEstimate(estimated_age=30.0),
            age_status=ModuleStatus.UNAVAILABLE,
        )


def test_invalid_status_and_unknown_fields_rejected() -> None:
    """Contract forbids unknown fields and invalid status literals."""
    bad_status = _base_valid_payload()
    bad_status["classical"]["status"] = "definitely_real"
    with pytest.raises(ValidationError):
        AnalysisResponse.model_validate(bad_status)

    extra_field = _base_valid_payload()
    extra_field["unexpected_key"] = True
    with pytest.raises(ValidationError):
        AnalysisResponse.model_validate(extra_field)


def test_health_error_and_limits_contracts() -> None:
    """GET /health, error responses, and Phase 0 limit constants match specification."""
    health = HealthResponse(
        status="ok",
        service="image-analysis-api",
        version="0.1.0-phase0",
        modules={
            "metadata": ModuleStatus.OK,
            "classical": ModuleStatus.UNAVAILABLE,
            "ai_models": ModuleStatus.UNAVAILABLE,
            "person_age": ModuleStatus.UNAVAILABLE,
        },
    )
    assert health.status == "ok"

    err = ErrorResponse(
        error_code=ErrorCode.FILE_TOO_LARGE,
        message="Dosya boyutu 10 MB sınırını aşıyor.",
        detail="max_bytes=10485760",
    )
    assert err.error_code == ErrorCode.FILE_TOO_LARGE
    assert DEFAULT_MAX_FILE_SIZE_BYTES == 10 * 1024 * 1024
    assert DEFAULT_MAX_MEGAPIXELS == pytest.approx(20.0)
    assert SUPPORTED_IMAGE_FORMATS == ("JPEG", "PNG", "GIF")


def test_service_interface_protocols_runtime_checkable() -> None:
    """Strategy protocols can be implemented cleanly by K1/K2/K3 services or mocks."""

    class _MockMetadata:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> MetadataResult:
            return MetadataResult(status=ModuleStatus.OK, tag_state=MetadataTagState.NOT_FOUND)

    class _MockClassical:
        algorithm_name = "ORB"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
            return ClassicalResult(
                status=ModuleStatus.UNCERTAIN,
                algorithm=self.algorithm_name,
                findings=[ClassicalFinding(description="Mock bulgu değil; örnek şema")],
            )

    class _MockAI:
        model_name = "mock_ai"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
            return AIModelResult(name=self.model_name, status=ModuleStatus.UNAVAILABLE)

    class _MockPersonAge:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
            return PersonAgeOutput(status=ModuleStatus.OK, persons=[], person_count=0)

    assert isinstance(_MockMetadata(), MetadataAnalyzer)
    assert isinstance(_MockClassical(), ClassicalForgeryAnalyzer)
    assert isinstance(_MockAI(), AIForgeryAnalyzer)
    assert isinstance(_MockPersonAge(), PersonAgeAnalyzer)


def test_bbox_and_interval_edge_validations() -> None:
    """Negative/inverted boxes, partial age ranges, count mismatches, and out-of-bounds boxes fail."""
    with pytest.raises(ValidationError, match="non-negative"):
        ClassicalFinding(description="negatif", bbox=(-1.0, 0.0, 10.0, 10.0))

    with pytest.raises(ValidationError, match="x2 > x1 and y2 > y1"):
        ClassicalFinding(description="ters", bbox=(50.0, 10.0, 20.0, 40.0))

    with pytest.raises(ValidationError, match="both be set or both be None"):
        AgeEstimate(range_min=20)

    bad_count = _base_valid_payload()
    bad_count["person_count"] = 2
    bad_count["persons"] = []
    with pytest.raises(ValidationError, match="must match len"):
        AnalysisResponse.model_validate(bad_count)

    bad_face_bounds = _base_valid_payload()
    bad_face_bounds["person_count"] = 1
    bad_face_bounds["persons"] = [
        {
            "id": 1,
            "bbox": [10.0, 10.0, 100.0, 200.0],
            "detection_score": 0.9,
            "age_estimate": {"estimated_age": 30.0},
            "age_status": "ok",
            "face_bbox": [10.0, 10.0, 700.0, 100.0],
        }
    ]
    with pytest.raises(ValidationError, match="face_bbox.*exceeds image bounds"):
        AnalysisResponse.model_validate(bad_face_bounds)

    bad_classical_bounds = _base_valid_payload()
    bad_classical_bounds["classical"] = {
        "status": "ok",
        "findings": [{"description": "taşan kutu", "bbox": [0.0, 0.0, 650.0, 100.0]}],
    }
    with pytest.raises(ValidationError, match="classical.finding.bbox.*exceeds image bounds"):
        AnalysisResponse.model_validate(bad_classical_bounds)

    with pytest.raises(ValidationError, match="person_count=None and persons=\\[\\]"):
        PersonAgeOutput(status=ModuleStatus.ERROR, person_count=0, persons=[])

    with pytest.raises(ValidationError, match="person_count must equal len"):
        PersonAgeOutput(status=ModuleStatus.OK, person_count=1, persons=[])

