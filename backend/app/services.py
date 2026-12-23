"""Orchestration service isolating each analysis module with timeout and contract guards (Phase 4 / P4-K1)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import TypeVar
from uuid import uuid4

from backend.app.config import AppSettings
from backend.app.registry import ModulesStatusResponse, ServiceRegistry
from backend.app.validators import validate_image_bytes
from backend.schemas.analysis import (
    AIModelResult,
    AnalysisResponse,
    ClassicalResult,
    HealthResponse,
    ImageInfo,
    MetadataResult,
    MetadataTagState,
    ModuleStatus,
)
from backend.schemas.interfaces import (
    AIForgeryAnalyzer,
    ClassicalForgeryAnalyzer,
    MetadataAnalyzer,
    PersonAgeAnalyzer,
    PersonAgeOutput,
)

T = TypeVar("T")

ETHICAL_DISCLAIMER = (
    "Sonuçlar kesin gerçeklik, kimlik veya yaş kanıtı değildir; "
    "yaş tahminleri erişim kontrolü veya hukuki karar için kullanılmaz."
)
MOCK_MODE_WARNING_PREFIX = (
    "Henüz bağlanmamış modüller mock yer tutucu olarak 'unavailable' döner ve gerçek model sonucu değildir"
)


def _bbox_within_bounds(bbox: tuple[float, float, float, float], image_info: ImageInfo) -> bool:
    x1, y1, x2, y2 = bbox
    return 0 <= x1 < x2 <= float(image_info.width) and 0 <= y1 < y2 <= float(image_info.height)


def _call_with_timeout(fn: Callable[[], T], timeout_seconds: float) -> T:
    """Execute a single module call with non-blocking shutdown on timeout."""
    if timeout_seconds <= 0:
        return fn()
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_seconds)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"Module exceeded {timeout_seconds:g}s timeout") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


class AnalysisService:
    """Coordinates content validation, centralized registry, and fault/timeout-isolated execution."""

    def __init__(
        self,
        *,
        settings: AppSettings | None = None,
        registry: ServiceRegistry | None = None,
        metadata_analyzer: MetadataAnalyzer | None = None,
        classical_analyzer: ClassicalForgeryAnalyzer | None = None,
        ai_analyzers: Sequence[AIForgeryAnalyzer] | None = None,
        person_age_analyzer: PersonAgeAnalyzer | None = None,
    ) -> None:
        self.settings = settings or AppSettings()
        if registry is not None:
            self.registry = registry
        else:
            self.registry = ServiceRegistry.build(
                metadata_analyzer=metadata_analyzer,
                classical_analyzer=classical_analyzer,
                ai_analyzers=ai_analyzers,
                person_age_analyzer=person_age_analyzer,
            )

        self.metadata_analyzer = self.registry.metadata_analyzer
        self.classical_analyzer = self.registry.classical_analyzer
        self.ai_analyzers = self.registry.ai_analyzers
        self.person_age_analyzer = self.registry.person_age_analyzer

    @classmethod
    def from_registry(
        cls,
        *,
        settings: AppSettings | None = None,
        registry: ServiceRegistry | None = None,
    ) -> AnalysisService:
        return cls(settings=settings, registry=registry or ServiceRegistry.build())

    @property
    def mock_module_names(self) -> list[str]:
        return [d.key for d in self.registry.descriptors if d.mode == "mock"]

    @property
    def has_mock_modules(self) -> bool:
        return bool(self.mock_module_names)

    def _overall_status(self) -> str:
        if any(d.status == ModuleStatus.ERROR for d in self.registry.descriptors):
            return "degraded"
        return "ok"

    def health(self) -> HealthResponse:
        """Report service health and per-module readiness status."""
        modules = {d.key: d.status for d in self.registry.descriptors}
        return HealthResponse(
            status="degraded" if self._overall_status() == "degraded" else "ok",
            service=self.settings.service_name,
            version=self.settings.app_version,
            modules=modules,
        )

    def modules_status(self) -> ModulesStatusResponse:
        """Return detailed module readiness descriptors for UI and integration checks."""
        return ModulesStatusResponse(
            service=self.settings.service_name,
            version=self.settings.app_version,
            overall_status="degraded" if self._overall_status() == "degraded" else "ok",
            has_mock_modules=self.has_mock_modules,
            modules=list(self.registry.descriptors),
        )

    def analyze(self, image_bytes: bytes, filename: str | None = None) -> AnalysisResponse:
        """Validate uploaded bytes and execute every module with strict fault & timeout isolation."""
        validated = validate_image_bytes(image_bytes, self.settings, filename=filename)
        image_info = validated.image_info
        raw_bytes = validated.raw_bytes

        warnings: list[str] = []
        if image_info.frame_policy_note:
            warnings.append(image_info.frame_policy_note)
        for item in validated.validation_warnings:
            if item not in warnings:
                warnings.append(item)
        if self.has_mock_modules:
            mock_list = ", ".join(self.mock_module_names)
            warnings.append(f"{MOCK_MODE_WARNING_PREFIX}: {mock_list}.")

        metadata_result = self._run_metadata(raw_bytes, image_info, warnings)
        classical_result = self._run_classical(raw_bytes, image_info, warnings)
        ai_results = self._run_ai_models(raw_bytes, image_info, warnings)
        person_output = self._run_person_age(raw_bytes, image_info, warnings)

        for item in person_output.warnings:
            if item not in warnings:
                warnings.append(item)

        warnings.append(ETHICAL_DISCLAIMER)

        return AnalysisResponse(
            analysis_id=str(uuid4()),
            image_info=image_info,
            metadata=metadata_result,
            classical=classical_result,
            ai_models=ai_results,
            persons=person_output.persons,
            person_count=person_output.person_count,
            person_detection_status=person_output.status,
            warnings=warnings,
        )

    def _run_metadata(
        self,
        image_bytes: bytes,
        image_info: ImageInfo,
        warnings: list[str],
    ) -> MetadataResult:
        try:
            result = _call_with_timeout(
                lambda: self.metadata_analyzer.analyze(image_bytes, image_info),
                self.settings.module_timeout_seconds,
            )
            if not isinstance(result, MetadataResult):
                raise TypeError("MetadataAnalyzer must return MetadataResult")
            return result
        except Exception as exc:
            reason = "zaman aşımına uğradı" if isinstance(exc, TimeoutError) else "hata verdi"
            warnings.append(f"Metadata modülü {reason}; diğer modül sonuçları korundu.")
            return MetadataResult(
                status=ModuleStatus.ERROR,
                findings=[],
                tag_state=MetadataTagState.UNREADABLE,
                message="Metadata okunurken beklenmeyen bir hata veya zaman aşımı oluştu.",
                error_detail=type(exc).__name__,
            )

    def _run_classical(
        self,
        image_bytes: bytes,
        image_info: ImageInfo,
        warnings: list[str],
    ) -> ClassicalResult:
        try:
            result = _call_with_timeout(
                lambda: self.classical_analyzer.analyze(image_bytes, image_info),
                self.settings.module_timeout_seconds,
            )
            if not isinstance(result, ClassicalResult):
                raise TypeError("ClassicalForgeryAnalyzer must return ClassicalResult")
            for finding in result.findings:
                if finding.bbox is not None and not _bbox_within_bounds(finding.bbox, image_info):
                    raise ValueError("classical.finding.bbox exceeds image bounds")
            return result
        except Exception as exc:
            reason = "zaman aşımına uğradı" if isinstance(exc, TimeoutError) else "hata verdi"
            warnings.append(f"Klasik sahtecilik modülü {reason}; diğer modül sonuçları korundu.")
            return ClassicalResult(
                status=ModuleStatus.ERROR,
                findings=[],
                algorithm=getattr(self.classical_analyzer, "algorithm_name", None),
                message="Klasik sahtecilik analizi sırasında hata, zaman aşımı veya sözleşme uyumsuzluğu oluştu.",
                error_detail=type(exc).__name__,
            )

    def _run_ai_models(
        self,
        image_bytes: bytes,
        image_info: ImageInfo,
        warnings: list[str],
    ) -> list[AIModelResult]:
        results: list[AIModelResult] = []
        for idx, analyzer in enumerate(self.ai_analyzers, start=1):
            model_name = getattr(analyzer, "model_name", f"ai_model_{idx}")
            try:
                result = _call_with_timeout(
                    lambda a=analyzer: a.analyze(image_bytes, image_info),
                    self.settings.module_timeout_seconds,
                )
                if not isinstance(result, AIModelResult):
                    raise TypeError("AIForgeryAnalyzer must return AIModelResult")
                results.append(result)
            except Exception as exc:
                reason = "zaman aşımına uğradı" if isinstance(exc, TimeoutError) else "hata verdi"
                warnings.append(
                    f"AI modeli '{model_name}' {reason}; diğer model ve modül sonuçları korundu."
                )
                results.append(
                    AIModelResult(
                        name=model_name,
                        status=ModuleStatus.ERROR,
                        score=None,
                        label=None,
                        error_detail=type(exc).__name__,
                    )
                )
        return results

    def _run_person_age(
        self,
        image_bytes: bytes,
        image_info: ImageInfo,
        warnings: list[str],
    ) -> PersonAgeOutput:
        try:
            output = _call_with_timeout(
                lambda: self.person_age_analyzer.analyze(image_bytes, image_info),
                self.settings.module_timeout_seconds,
            )
            if not isinstance(output, PersonAgeOutput):
                raise TypeError("PersonAgeAnalyzer must return PersonAgeOutput")
            seen_ids: set[int] = set()
            for person in output.persons:
                if person.id in seen_ids:
                    raise ValueError(f"Duplicate person id: {person.id}")
                seen_ids.add(person.id)
                if not _bbox_within_bounds(person.bbox, image_info):
                    raise ValueError("person.bbox exceeds image bounds")
                if person.face_bbox is not None and not _bbox_within_bounds(person.face_bbox, image_info):
                    raise ValueError("person.face_bbox exceeds image bounds")
            return output
        except Exception as exc:
            reason = "zaman aşımına uğradı" if isinstance(exc, TimeoutError) else "hata verdi"
            warnings.append(
                f"Kişi ve yaş modülü {reason} ({type(exc).__name__}); kişi sayısı null olarak raporlandı."
            )
            return PersonAgeOutput(
                status=ModuleStatus.ERROR,
                persons=[],
                person_count=None,
                warnings=[],
            )
