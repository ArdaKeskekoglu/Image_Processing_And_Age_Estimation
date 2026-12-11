"""Centralized service/model loader and module status registry (Phase 6 / P6-K1).

Per docs/03-teknik-mimari.md: model/service loading is managed from one place.
K2 (backend.forgery) and K3 (backend.person_age) modules are discovered cleanly
over shared interfaces without modifying their directories or crashing when absent.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from backend.app.metadata import MetadataService
from backend.app.mocks import (
    MockAIForgeryAnalyzer,
    MockClassicalForgeryAnalyzer,
    MockPersonAgeAnalyzer,
)
from backend.schemas.analysis import (
    AIModelResult,
    ClassicalResult,
    ImageInfo,
    ModuleStatus,
)
from backend.schemas.interfaces import (
    AIForgeryAnalyzer,
    ClassicalForgeryAnalyzer,
    MetadataAnalyzer,
    PersonAgeAnalyzer,
    PersonAgeOutput,
)

ModuleMode = Literal["real", "mock", "error"]
AnalyzerT = TypeVar("AnalyzerT")


class ModuleDescriptor(BaseModel):
    """Status metadata for a single module exposed by GET /api/modules."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    owner: Literal["K1", "K2", "K3"]
    user_stories: list[str] = Field(default_factory=list)
    status: ModuleStatus
    mode: ModuleMode
    detail: str | None = None


class ModulesStatusResponse(BaseModel):
    """Response model for GET /api/modules."""

    model_config = ConfigDict(extra="forbid")

    service: str = Field(..., min_length=1)
    version: str = Field(..., min_length=1)
    overall_status: Literal["ok", "degraded", "error"]
    has_mock_modules: bool
    modules: list[ModuleDescriptor] = Field(default_factory=list)


class _LoadErrorClassicalAnalyzer:
    """Isolated fallback when K2 classical module fails during initialization."""

    is_mock: bool = False
    is_load_error: bool = True
    algorithm_name: str = "UNAVAILABLE"

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
        return ClassicalResult(
            status=ModuleStatus.ERROR,
            findings=[],
            algorithm=None,
            message="Klasik sahtecilik modülü başlatılamadı.",
            error_detail=self.reason,
        )


class _LoadErrorAIAnalyzer:
    """Isolated fallback when K2 AI models fail during initialization."""

    is_mock: bool = False
    is_load_error: bool = True

    def __init__(self, model_name: str, reason: str) -> None:
        self.model_name = model_name
        self.reason = reason

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
        return AIModelResult(
            name=self.model_name,
            status=ModuleStatus.ERROR,
            score=None,
            label=None,
            error_detail=self.reason,
        )


class _LoadErrorPersonAgeAnalyzer:
    """Isolated fallback when K3 person/age module fails during initialization."""

    is_mock: bool = False
    is_load_error: bool = True

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
        return PersonAgeOutput(
            status=ModuleStatus.ERROR,
            persons=[],
            person_count=None,
            warnings=[f"Kişi ve yaş modülü başlatılamadı ({self.reason}); kişi sayısı null döndürüldü."],
        )


@dataclass(frozen=True)
class _ImportOutcome:
    module: Any | None
    state: Literal["loaded", "missing", "error"]
    reason: str | None = None
    detail: str | None = None


def _is_mock(component: object) -> bool:
    return bool(getattr(component, "is_mock", False))


def _is_load_error(component: object) -> bool:
    return bool(getattr(component, "is_load_error", False))


def _has_analyze_method(component: object) -> bool:
    return callable(getattr(component, "analyze", None))


def _component_mode_status(component: object) -> tuple[ModuleMode, ModuleStatus]:
    if _is_load_error(component):
        return "error", ModuleStatus.ERROR
    if _is_mock(component):
        return "mock", ModuleStatus.UNAVAILABLE
    return "real", ModuleStatus.OK


def _import_module_safe(
    module_importer: Callable[[str], Any],
    package_name: str,
    label: str,
) -> _ImportOutcome:
    """Import an optional K2/K3 package while separating absent packages from broken dependencies."""
    try:
        return _ImportOutcome(module=module_importer(package_name), state="loaded")
    except ModuleNotFoundError as exc:
        if exc.name in (package_name, "backend"):
            return _ImportOutcome(
                module=None,
                state="missing",
                detail=f"{package_name} henüz repoda yok; mock yer tutucu aktif.",
            )
        return _ImportOutcome(
            module=None,
            state="error",
            reason=f"load_error:{type(exc).__name__}",
            detail=f"{label} bağımlılığı eksik ({exc.name}).",
        )
    except Exception as exc:
        return _ImportOutcome(
            module=None,
            state="error",
            reason=f"load_error:{type(exc).__name__}",
            detail=f"{label} yüklenirken hata oluştu ({type(exc).__name__}).",
        )


def _discover_single_analyzer(
    *,
    module_importer: Callable[[str], Any],
    package_name: str,
    factory_name: str,
    label: str,
    mock_factory: Callable[[], AnalyzerT],
    error_factory: Callable[[str], AnalyzerT],
    success_detail: Callable[[AnalyzerT], str],
) -> tuple[AnalyzerT, ModuleMode, ModuleStatus, str]:
    """Shared discovery flow for single-service K2/K3 factories."""
    outcome = _import_module_safe(module_importer, package_name, label)
    if outcome.state == "missing":
        return mock_factory(), "mock", ModuleStatus.UNAVAILABLE, outcome.detail or ""
    if outcome.state == "error":
        return error_factory(outcome.reason or "load_error"), "error", ModuleStatus.ERROR, outcome.detail or ""

    factory = getattr(outcome.module, factory_name, None)
    if not callable(factory):
        return (
            mock_factory(),
            "mock",
            ModuleStatus.UNAVAILABLE,
            f"{package_name}.{factory_name} tanımlı değil; mock yer tutucu aktif.",
        )

    try:
        instance = factory()
        if not _has_analyze_method(instance):
            raise TypeError(f"{factory_name} must return an object with analyze()")
        mode, status = _component_mode_status(instance)
        return instance, mode, status, success_detail(instance)
    except Exception as exc:
        reason = f"init_error:{type(exc).__name__}"
        return (
            error_factory(reason),
            "error",
            ModuleStatus.ERROR,
            f"{label} başlatılamadı ({type(exc).__name__}).",
        )


def _discover_ai_analyzers(
    module_importer: Callable[[str], Any],
) -> tuple[tuple[AIForgeryAnalyzer, ...], ModuleMode, ModuleStatus, str]:
    """Discovery flow for K2's multi-model AI forgery factory."""
    default_mocks: tuple[AIForgeryAnalyzer, ...] = (
        MockAIForgeryAnalyzer("ai_model_a_mock"),
        MockAIForgeryAnalyzer("ai_model_b_mock"),
    )
    outcome = _import_module_safe(module_importer, "backend.forgery", "K2 AI modülü")
    if outcome.state == "missing":
        return default_mocks, "mock", ModuleStatus.UNAVAILABLE, outcome.detail or ""
    if outcome.state == "error":
        return (
            (_LoadErrorAIAnalyzer("ai_model_loader", outcome.reason or "load_error"),),
            "error",
            ModuleStatus.ERROR,
            outcome.detail or "",
        )

    factory = getattr(outcome.module, "create_ai_analyzers", None)
    if not callable(factory):
        return (
            default_mocks,
            "mock",
            ModuleStatus.UNAVAILABLE,
            "backend.forgery.create_ai_analyzers tanımlı değil; mock yer tutucular aktif.",
        )

    try:
        loaded = tuple(factory())
        if not loaded:
            return (
                default_mocks,
                "mock",
                ModuleStatus.UNAVAILABLE,
                "K2 AI fabrikası boş liste döndürdü; mock yer tutucular aktif.",
            )
        if not all(_has_analyze_method(model) for model in loaded):
            raise TypeError("Every AI analyzer must provide a callable analyze() method")
        names = ", ".join(getattr(m, "model_name", "model") for m in loaded)
        return loaded, "real", ModuleStatus.OK, f"K2 AI modelleri yüklendi ({names})."
    except Exception as exc:
        reason = f"init_error:{type(exc).__name__}"
        return (
            (_LoadErrorAIAnalyzer("ai_model_loader", reason),),
            "error",
            ModuleStatus.ERROR,
            f"K2 AI modelleri başlatılamadı ({type(exc).__name__}).",
        )


def _describe_injected_ai(
    ai_analyzers: Sequence[AIForgeryAnalyzer],
) -> tuple[tuple[AIForgeryAnalyzer, ...], ModuleMode, ModuleStatus, str]:
    ai_tuple = tuple(ai_analyzers)
    if not ai_tuple:
        return ai_tuple, "mock", ModuleStatus.UNAVAILABLE, "Tanımlı AI modeli yok."
    if any(_is_load_error(m) for m in ai_tuple):
        return ai_tuple, "error", ModuleStatus.ERROR, "Bir veya daha fazla AI modeli başlatılamadı."
    if any(_is_mock(m) for m in ai_tuple):
        return ai_tuple, "mock", ModuleStatus.UNAVAILABLE, "Mock AI yer tutucuları aktif (K2 modelleri bağlı değil)."
    model_names = ", ".join(getattr(m, "model_name", "model") for m in ai_tuple)
    return ai_tuple, "real", ModuleStatus.OK, f"Aktif AI modelleri: {model_names}"


@dataclass(frozen=True)
class ServiceRegistry:
    """Holds centrally loaded module instances and their live status descriptors."""

    metadata_analyzer: MetadataAnalyzer
    classical_analyzer: ClassicalForgeryAnalyzer
    ai_analyzers: tuple[AIForgeryAnalyzer, ...]
    person_age_analyzer: PersonAgeAnalyzer
    descriptors: tuple[ModuleDescriptor, ...]

    @classmethod
    def build(
        cls,
        *,
        module_importer: Callable[[str], Any] = importlib.import_module,
        metadata_analyzer: MetadataAnalyzer | None = None,
        classical_analyzer: ClassicalForgeryAnalyzer | None = None,
        ai_analyzers: Sequence[AIForgeryAnalyzer] | None = None,
        person_age_analyzer: PersonAgeAnalyzer | None = None,
    ) -> ServiceRegistry:
        """Discover K1/K2/K3 analyzers centrally with safe mock/error fallbacks."""
        meta = metadata_analyzer or MetadataService()
        meta_mode, meta_status = _component_mode_status(meta)
        meta_detail = (
            "EXIF, PNG metin, GIF yorum, XMP ve C2PA belirteç ayrıştırması aktif."
            if meta_mode == "real"
            else "Mock yer tutucu aktif."
        )

        classical, cls_mode, cls_status, cls_detail = cls._resolve_classical(
            classical_analyzer, module_importer
        )
        ai_tuple, ai_mode, ai_status, ai_detail = (
            _describe_injected_ai(ai_analyzers)
            if ai_analyzers is not None
            else _discover_ai_analyzers(module_importer)
        )
        person_age, pa_mode, pa_status, pa_detail = cls._resolve_person_age(
            person_age_analyzer, module_importer
        )

        descriptors = (
            ModuleDescriptor(
                key="validation",
                display_name="Dosya Doğrulama ve GIF Politikası",
                owner="K1",
                user_stories=["US-01"],
                status=ModuleStatus.OK,
                mode="real",
                detail="İçerik tabanlı Pillow doğrulaması aktif (JPEG, PNG, GIF; ≤10 MB, ≤20 MP).",
            ),
            ModuleDescriptor(
                key="metadata",
                display_name="Dosya Metadata ve AI Etiketi",
                owner="K1",
                user_stories=["US-04"],
                status=meta_status,
                mode=meta_mode,
                detail=meta_detail,
            ),
            ModuleDescriptor(
                key="classical",
                display_name="Klasik Sahtecilik Analizi",
                owner="K2",
                user_stories=["US-02"],
                status=cls_status,
                mode=cls_mode,
                detail=cls_detail,
            ),
            ModuleDescriptor(
                key="ai_models",
                display_name="AI Sahtecilik Modelleri",
                owner="K2",
                user_stories=["US-03"],
                status=ai_status,
                mode=ai_mode,
                detail=ai_detail,
            ),
            ModuleDescriptor(
                key="person_age",
                display_name="Kişi Sayısı ve Yaklaşık Yaş Tahmini",
                owner="K3",
                user_stories=["US-05", "US-06"],
                status=pa_status,
                mode=pa_mode,
                detail=pa_detail,
            ),
        )

        return cls(
            metadata_analyzer=meta,
            classical_analyzer=classical,
            ai_analyzers=ai_tuple,
            person_age_analyzer=person_age,
            descriptors=descriptors,
        )

    @staticmethod
    def _resolve_classical(
        injected: ClassicalForgeryAnalyzer | None,
        module_importer: Callable[[str], Any],
    ) -> tuple[ClassicalForgeryAnalyzer, ModuleMode, ModuleStatus, str]:
        if injected is not None:
            mode, status = _component_mode_status(injected)
            detail = (
                f"Algoritma: {getattr(injected, 'algorithm_name', 'bilinmiyor')}"
                if mode == "real"
                else "Mock yer tutucu aktif (K2 modülü bağlı değil)."
            )
            return injected, mode, status, detail
        return _discover_single_analyzer(
            module_importer=module_importer,
            package_name="backend.forgery",
            factory_name="create_classical_analyzer",
            label="K2 klasik modülü",
            mock_factory=MockClassicalForgeryAnalyzer,
            error_factory=_LoadErrorClassicalAnalyzer,
            success_detail=lambda inst: f"K2 klasik sahtecilik servisi yüklendi ({getattr(inst, 'algorithm_name', 'özel')}).",
        )

    @staticmethod
    def _resolve_person_age(
        injected: PersonAgeAnalyzer | None,
        module_importer: Callable[[str], Any],
    ) -> tuple[PersonAgeAnalyzer, ModuleMode, ModuleStatus, str]:
        if injected is not None:
            mode, status = _component_mode_status(injected)
            detail = (
                "Kişi tespiti ve yaklaşık yaş tahmini servisi aktif."
                if mode == "real"
                else "Mock yer tutucu aktif (K3 modülü bağlı değil)."
            )
            return injected, mode, status, detail
        return _discover_single_analyzer(
            module_importer=module_importer,
            package_name="backend.person_age",
            factory_name="create_person_age_analyzer",
            label="K3 kişi/yaş modülü",
            mock_factory=MockPersonAgeAnalyzer,
            error_factory=_LoadErrorPersonAgeAnalyzer,
            success_detail=lambda _inst: "K3 kişi tespiti ve yaş tahmini servisi yüklendi.",
        )
