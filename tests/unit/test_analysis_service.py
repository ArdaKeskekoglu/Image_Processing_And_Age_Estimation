"""Unit tests for AnalysisService mock labeling and module fault isolation (P1-K1)."""

from __future__ import annotations

import io

from PIL import Image

from backend.app.mocks import MockMetadataAnalyzer
from backend.app.registry import ServiceRegistry
from backend.app.services import ETHICAL_DISCLAIMER, MOCK_MODE_WARNING_PREFIX, AnalysisService
from backend.schemas.analysis import (
    AIModelResult,
    ClassicalResult,
    ImageInfo,
    MetadataResult,
    MetadataTagState,
    ModuleStatus,
)
from backend.schemas.interfaces import PersonAgeOutput


def _jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(buf, format="JPEG")
    return buf.getvalue()


def _gif_bytes() -> bytes:
    buf = io.BytesIO()
    frames = [Image.new("RGB", (32, 32), color=(c, 50, 50)) for c in (20, 120)]
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
    return buf.getvalue()


def _missing_optional_modules(name: str):
    raise ModuleNotFoundError(name=name)


def test_default_service_runs_real_metadata_and_transparent_mocks() -> None:
    # Isolate mock-fallback service test from optional K2/K3 packages present in repo
    service = AnalysisService(registry=ServiceRegistry.build(module_importer=_missing_optional_modules))
    health = service.health()
    assert health.status == "ok"
    assert health.modules["validation"] == ModuleStatus.OK
    assert health.modules["metadata"] == ModuleStatus.OK
    assert health.modules["classical"] == ModuleStatus.UNAVAILABLE
    assert health.modules["ai_models"] == ModuleStatus.UNAVAILABLE
    assert health.modules["person_age"] == ModuleStatus.UNAVAILABLE

    result = service.analyze(_jpeg_bytes(), filename="sample.jpg")
    assert result.metadata.status == ModuleStatus.OK
    assert result.metadata.tag_state == MetadataTagState.NOT_FOUND
    assert result.classical.status == ModuleStatus.UNAVAILABLE
    assert len(result.ai_models) == 2
    assert all(m.status == ModuleStatus.UNAVAILABLE and m.score is None for m in result.ai_models)
    assert result.person_count is None
    assert result.persons == []
    assert any(w.startswith(MOCK_MODE_WARNING_PREFIX) for w in result.warnings)
    assert ETHICAL_DISCLAIMER in result.warnings


def test_explicit_mock_metadata_analyzer_still_supported() -> None:
    service = AnalysisService(metadata_analyzer=MockMetadataAnalyzer())
    assert service.health().modules["metadata"] == ModuleStatus.UNAVAILABLE
    result = service.analyze(_jpeg_bytes())
    assert result.metadata.status == ModuleStatus.UNAVAILABLE
    assert "metadata" in service.mock_module_names


def test_gif_analysis_includes_first_frame_warning() -> None:
    service = AnalysisService()
    result = service.analyze(_gif_bytes(), filename="anim.gif")
    assert result.image_info.format == "GIF"
    assert result.image_info.is_animated is True
    assert result.image_info.frame_analyzed == 0
    assert result.image_info.frame_policy_note in result.warnings


def test_fault_isolation_preserves_other_modules_when_one_fails() -> None:
    class _OkMetadata:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> MetadataResult:
            return MetadataResult(
                status=ModuleStatus.OK,
                tag_state=MetadataTagState.NOT_FOUND,
                findings=[],
                message="AI etiketi bulunamadı.",
            )

    class _FailingClassical:
        algorithm_name = "ORB"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
            raise RuntimeError("OpenCV failure simulation")

    class _FailingAI:
        model_name = "cnn_fail"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
            raise ValueError("Model A crash simulation")

    class _WorkingAI:
        model_name = "vit_ok"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
            return AIModelResult(
                name=self.model_name,
                status=ModuleStatus.OK,
                score=0.42,
                label="uncertain",
            )

    class _FailingPersonAge:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
            raise TimeoutError("Detector timeout simulation")

    service = AnalysisService(
        metadata_analyzer=_OkMetadata(),
        classical_analyzer=_FailingClassical(),
        ai_analyzers=[_FailingAI(), _WorkingAI()],
        person_age_analyzer=_FailingPersonAge(),
    )

    assert service.has_mock_modules is False
    result = service.analyze(_jpeg_bytes())

    # Successful modules preserved
    assert result.metadata.status == ModuleStatus.OK
    assert result.metadata.tag_state == MetadataTagState.NOT_FOUND
    assert result.ai_models[1].name == "vit_ok"
    assert result.ai_models[1].status == ModuleStatus.OK
    assert result.ai_models[1].score == 0.42

    # Failing modules isolated cleanly
    assert result.classical.status == ModuleStatus.ERROR
    assert result.classical.error_detail == "RuntimeError"
    assert result.ai_models[0].name == "cnn_fail"
    assert result.ai_models[0].status == ModuleStatus.ERROR
    assert result.ai_models[0].score is None
    assert result.person_count is None
    assert result.persons == []
    assert result.person_detection_status == ModuleStatus.ERROR
    assert not any(w.startswith(MOCK_MODE_WARNING_PREFIX) for w in result.warnings)


def test_metadata_exception_isolated_as_unreadable_error() -> None:
    class _BrokenMetadata:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> MetadataResult:
            raise KeyError("corrupt exif tag")

    service = AnalysisService(metadata_analyzer=_BrokenMetadata())
    result = service.analyze(_jpeg_bytes())
    assert result.metadata.status == ModuleStatus.ERROR
    assert result.metadata.tag_state == MetadataTagState.UNREADABLE
    assert result.metadata.error_detail == "KeyError"
