"""Unit tests for per-module timeout protection, registry signature validation, and multi-fault isolation (P4-K1)."""

from __future__ import annotations

import io
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from backend.app.config import AppSettings
from backend.app.registry import ServiceRegistry
from backend.app.services import AnalysisService
from backend.schemas.analysis import (
    AIModelResult,
    ClassicalResult,
    ImageInfo,
    MetadataResult,
    MetadataTagState,
    ModuleStatus,
)
from backend.schemas.interfaces import PersonAgeOutput


def _sample_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(110, 120, 130)).save(buf, format="PNG")
    return buf.getvalue()


def test_slow_ai_and_person_modules_time_out_without_breaking_fast_modules() -> None:
    class _SlowAI:
        model_name = "slow_cnn"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
            time.sleep(0.25)
            return AIModelResult(name=self.model_name, status=ModuleStatus.OK, score=0.5, label="late")

    class _FastAI:
        model_name = "fast_vit"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
            return AIModelResult(name=self.model_name, status=ModuleStatus.OK, score=0.28, label="low_signal")

    class _SlowPerson:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
            time.sleep(0.25)
            return PersonAgeOutput(status=ModuleStatus.OK, persons=[], person_count=0)

    cfg = AppSettings(module_timeout_seconds=0.05)
    service = AnalysisService(
        settings=cfg,
        ai_analyzers=[_SlowAI(), _FastAI()],
        person_age_analyzer=_SlowPerson(),
    )

    resp = service.analyze(_sample_png())
    # Real K1 metadata and fast AI model survive
    assert resp.metadata.status == ModuleStatus.OK
    assert resp.ai_models[1].name == "fast_vit"
    assert resp.ai_models[1].status == ModuleStatus.OK
    assert resp.ai_models[1].score == pytest.approx(0.28)

    # Timed-out modules cleanly isolated
    assert resp.ai_models[0].name == "slow_cnn"
    assert resp.ai_models[0].status == ModuleStatus.ERROR
    assert resp.ai_models[0].error_detail == "TimeoutError"
    assert resp.ai_models[0].score is None

    assert resp.person_count is None
    assert resp.persons == []
    assert resp.person_detection_status == ModuleStatus.ERROR
    assert any("zaman aşımına uğradı" in w for w in resp.warnings)


def test_slow_metadata_and_classical_time_out_independently() -> None:
    class _SlowMetadata:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> MetadataResult:
            time.sleep(0.25)
            return MetadataResult(status=ModuleStatus.OK, tag_state=MetadataTagState.NOT_FOUND)

    class _SlowClassical:
        algorithm_name = "SIFT"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
            time.sleep(0.25)
            return ClassicalResult(status=ModuleStatus.OK, algorithm="SIFT", findings=[])

    cfg = AppSettings(module_timeout_seconds=0.05)
    service = AnalysisService(
        settings=cfg,
        metadata_analyzer=_SlowMetadata(),
        classical_analyzer=_SlowClassical(),
    )
    resp = service.analyze(_sample_png())

    assert resp.metadata.status == ModuleStatus.ERROR
    assert resp.metadata.tag_state == MetadataTagState.UNREADABLE
    assert resp.metadata.error_detail == "TimeoutError"
    assert resp.classical.status == ModuleStatus.ERROR
    assert resp.classical.error_detail == "TimeoutError"


def test_registry_rejects_invalid_factory_objects_missing_analyze_method() -> None:
    forgery_mod = SimpleNamespace(
        create_classical_analyzer=lambda: object(),
        create_ai_analyzers=lambda: [object()],
    )
    person_mod = SimpleNamespace(create_person_age_analyzer=lambda: "not_an_analyzer")

    def _importer(name: str):
        if name == "backend.forgery":
            return forgery_mod
        if name == "backend.person_age":
            return person_mod
        raise ModuleNotFoundError(name=name)

    registry = ServiceRegistry.build(module_importer=_importer)
    service = AnalysisService(registry=registry)

    health = service.health()
    assert health.status == "degraded"
    assert health.modules["classical"] == ModuleStatus.ERROR
    assert health.modules["ai_models"] == ModuleStatus.ERROR
    assert health.modules["person_age"] == ModuleStatus.ERROR

    resp = service.analyze(_sample_png())
    assert resp.metadata.status == ModuleStatus.OK
    assert resp.classical.status == ModuleStatus.ERROR
    assert resp.ai_models[0].status == ModuleStatus.ERROR
    assert resp.person_count is None


def test_simultaneous_multi_module_crashes_preserve_remaining_results() -> None:
    class _CrashClassical:
        algorithm_name = "ORB"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
            raise RuntimeError("classical boom")

    class _CrashAI:
        model_name = "model_a"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
            raise RuntimeError("ai boom")

    class _OkAI:
        model_name = "model_b"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
            return AIModelResult(name="model_b", status=ModuleStatus.OK, score=0.55, label="uncertain")

    class _CrashPerson:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
            raise MemoryError("oom simulation")

    service = AnalysisService(
        classical_analyzer=_CrashClassical(),
        ai_analyzers=[_CrashAI(), _OkAI()],
        person_age_analyzer=_CrashPerson(),
    )
    resp = service.analyze(_sample_png())
    assert resp.metadata.status == ModuleStatus.OK
    assert resp.classical.status == ModuleStatus.ERROR
    assert resp.ai_models[0].status == ModuleStatus.ERROR
    assert resp.ai_models[1].status == ModuleStatus.OK
    assert resp.ai_models[1].score == pytest.approx(0.55)
    assert resp.person_count is None
    assert resp.person_detection_status == ModuleStatus.ERROR


def test_module_timeout_env_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODULE_TIMEOUT_SECONDS", "12.5")
    cfg = AppSettings.from_env()
    assert cfg.module_timeout_seconds == pytest.approx(12.5)
