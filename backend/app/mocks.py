"""Explicitly labeled Phase 1 mock analyzers (never presented as real model results).

Per AGENTS.md: missing modules may be tested via mocks over the shared interfaces,
but mock responses must never be presented as real analysis outputs.
"""

from __future__ import annotations

from backend.schemas.analysis import (
    AIModelResult,
    ClassicalResult,
    ImageInfo,
    MetadataResult,
    ModuleStatus,
)
from backend.schemas.interfaces import PersonAgeOutput


class MockMetadataAnalyzer:
    """Phase 1 placeholder for US-04 metadata inspection (to be implemented in P2-K1)."""

    is_mock: bool = True

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> MetadataResult:
        return MetadataResult(
            status=ModuleStatus.UNAVAILABLE,
            findings=[],
            tag_state=None,
            message=(
                "Faz 1 mock yer tutucu: metadata ve AI etiketi ayrıştırma Faz 2 (P2-K1) "
                "aşamasında eklenecektir. Gerçek analiz sonucu değildir."
            ),
            error_detail="mock_mode:metadata_not_implemented_yet",
        )


class MockClassicalForgeryAnalyzer:
    """Phase 1 placeholder for US-02 classical forgery detection (K2)."""

    is_mock: bool = True
    algorithm_name: str = "MOCK_CLASSICAL"

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
        return ClassicalResult(
            status=ModuleStatus.UNAVAILABLE,
            findings=[],
            algorithm=None,
            keypoint_count=None,
            match_count=None,
            message=(
                "Faz 1 mock yer tutucu: klasik sahtecilik modülü (K2 / US-02) henüz bağlı değildir. "
                "Gerçek analiz sonucu değildir."
            ),
            error_detail="mock_mode:classical_service_not_connected",
        )


class MockAIForgeryAnalyzer:
    """Phase 1 placeholder for one independent AI forgery classifier (K2 / US-03)."""

    is_mock: bool = True

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
        return AIModelResult(
            name=self.model_name,
            status=ModuleStatus.UNAVAILABLE,
            score=None,
            label=None,
            score_meaning=(
                "0.0–1.0 arası yapay/manipüle olasılık skoru (Faz 1 mock yer tutucu; "
                "kesin gerçeklik kanıtı değildir)."
            ),
            threshold=None,
            model_version="phase1-mock",
            error_detail="mock_mode:ai_model_not_connected",
        )


class MockPersonAgeAnalyzer:
    """Phase 1 placeholder for person detection & approximate age estimation (K3 / US-05, US-06)."""

    is_mock: bool = True

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
        return PersonAgeOutput(
            status=ModuleStatus.UNAVAILABLE,
            persons=[],
            person_count=None,
            warnings=[
                "Faz 1 mock yer tutucu: kişi tespiti ve yaş tahmini modülü (K3 / US-05, US-06) "
                "henüz bağlı değildir."
            ],
        )
