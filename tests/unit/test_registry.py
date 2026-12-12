"""Unit tests for centralized ServiceRegistry discovery and fault fallbacks (P3-K1)."""

from __future__ import annotations

import importlib
import io
from types import SimpleNamespace

from PIL import Image

from backend.app.registry import ServiceRegistry
from backend.app.services import AnalysisService
from backend.schemas.analysis import (
    AIModelResult,
    ClassicalResult,
    ImageInfo,
    ModuleStatus,
)
from backend.schemas.interfaces import PersonAgeOutput


def _sample_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(90, 90, 90)).save(buf, format="PNG")
    return buf.getvalue()


class _StubClassical:
    algorithm_name = "ORB"

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
        return ClassicalResult(status=ModuleStatus.OK, algorithm="ORB", findings=[])


class _StubAI:
    def __init__(self, model_name: str, score: float) -> None:
        self.model_name = model_name
        self._score = score

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
        return AIModelResult(name=self.model_name, status=ModuleStatus.OK, score=self._score, label="low_signal")


class _StubPersonAge:
    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
        return PersonAgeOutput(status=ModuleStatus.OK, persons=[], person_count=0)


def _missing_optional_modules(name: str):
    raise ModuleNotFoundError(name=name)


def test_default_registry_uses_real_k1_and_mock_k2_k3() -> None:
    # Isolate mock-fallback verification from optional K2/K3 packages present in repo
    registry = ServiceRegistry.build(module_importer=_missing_optional_modules)
    by_key = {d.key: d for d in registry.descriptors}

    assert by_key["validation"].mode == "real"
    assert by_key["metadata"].mode == "real"
    assert by_key["classical"].mode == "mock"
    assert by_key["classical"].status == ModuleStatus.UNAVAILABLE
    assert by_key["ai_models"].mode == "mock"
    assert by_key["person_age"].mode == "mock"


def test_registry_partial_real_discovery_with_present_k3_and_mock_k2() -> None:
    # Deterministically isolate partial real discovery (K3 real, K2 missing -> mock)
    def _only_k3_importer(name: str):
        if name == "backend.person_age":
            return importlib.import_module(name)
        raise ModuleNotFoundError(name=name)

    registry = ServiceRegistry.build(module_importer=_only_k3_importer)
    by_key = {d.key: d for d in registry.descriptors}

    assert by_key["validation"].mode == "real"
    assert by_key["metadata"].mode == "real"
    assert by_key["person_age"].mode == "real"
    assert by_key["person_age"].status == ModuleStatus.OK
    assert by_key["classical"].mode == "mock"
    assert by_key["ai_models"].mode == "mock"


def test_registry_default_real_discovery_finds_k1_k2_k3() -> None:
    # Default discovery finds real K1, K2 (classical + ai_models), and K3 (person_age)
    registry = ServiceRegistry.build()
    by_key = {d.key: d for d in registry.descriptors}

    for key in ("validation", "metadata", "classical", "ai_models", "person_age"):
        assert by_key[key].mode == "real"
        assert by_key[key].status == ModuleStatus.OK

    service = AnalysisService(registry=registry)
    assert service.has_mock_modules is False


def test_registry_discovers_k2_and_k3_factories_when_present() -> None:
    forgery_mod = SimpleNamespace(
        create_classical_analyzer=lambda: _StubClassical(),
        create_ai_analyzers=lambda: [_StubAI("xception_stub", 0.21), _StubAI("vit_stub", 0.34)],
    )
    person_mod = SimpleNamespace(create_person_age_analyzer=lambda: _StubPersonAge())

    def _importer(name: str):
        if name == "backend.forgery":
            return forgery_mod
        if name == "backend.person_age":
            return person_mod
        raise ModuleNotFoundError(name=name)

    registry = ServiceRegistry.build(module_importer=_importer)
    service = AnalysisService(registry=registry)

    assert service.has_mock_modules is False
    assert service.health().status == "ok"
    assert all(d.mode == "real" and d.status == ModuleStatus.OK for d in registry.descriptors)

    resp = service.analyze(_sample_png())
    assert resp.classical.algorithm == "ORB"
    assert len(resp.ai_models) == 2
    assert resp.person_count == 0


def test_registry_isolates_missing_dependencies_and_init_errors() -> None:
    def _broken_importer(name: str):
        if name == "backend.forgery":
            err = ModuleNotFoundError("No module named 'cv2'")
            err.name = "cv2"
            raise err
        if name == "backend.person_age":
            return SimpleNamespace(
                create_person_age_analyzer=lambda: (_ for _ in ()).throw(RuntimeError("weights missing"))
            )
        raise ModuleNotFoundError(name=name)

    registry = ServiceRegistry.build(module_importer=_broken_importer)
    service = AnalysisService(registry=registry)

    health = service.health()
    assert health.status == "degraded"
    assert health.modules["classical"] == ModuleStatus.ERROR
    assert health.modules["ai_models"] == ModuleStatus.ERROR
    assert health.modules["person_age"] == ModuleStatus.ERROR
    assert health.modules["metadata"] == ModuleStatus.OK

    resp = service.analyze(_sample_png())
    assert resp.metadata.status == ModuleStatus.OK
    assert resp.classical.status == ModuleStatus.ERROR
    assert resp.ai_models[0].status == ModuleStatus.ERROR
    assert resp.person_count is None
    assert resp.person_detection_status == ModuleStatus.ERROR


def test_registry_handles_missing_factory_and_empty_ai_list_gracefully() -> None:
    forgery_mod = SimpleNamespace(create_ai_analyzers=lambda: [])
    person_mod = SimpleNamespace()

    def _importer(name: str):
        if name == "backend.forgery":
            return forgery_mod
        if name == "backend.person_age":
            return person_mod
        raise ModuleNotFoundError(name=name)

    registry = ServiceRegistry.build(module_importer=_importer)
    by_key = {d.key: d for d in registry.descriptors}
    assert by_key["classical"].mode == "mock"
    assert by_key["ai_models"].mode == "mock"
    assert by_key["person_age"].mode == "mock"


def test_registry_isolates_general_import_and_k2_init_errors() -> None:
    forgery_mod = SimpleNamespace(
        create_classical_analyzer=lambda: (_ for _ in ()).throw(RuntimeError("orb init failed")),
        create_ai_analyzers=lambda: (_ for _ in ()).throw(ValueError("gpu unavailable")),
    )

    def _importer(name: str):
        if name == "backend.forgery":
            return forgery_mod
        if name == "backend.person_age":
            raise ImportError("corrupt extension")
        raise ModuleNotFoundError(name=name)

    registry = ServiceRegistry.build(module_importer=_importer)
    by_key = {d.key: d for d in registry.descriptors}
    assert by_key["classical"].mode == "error"
    assert by_key["ai_models"].mode == "error"
    assert by_key["person_age"].mode == "error"
