"""Service interfaces (Strategy pattern) connecting K1, K2, and K3 modules.

K1 orchestrates these interfaces in AnalysisService without coupling to
concrete model implementations. Missing modules can be mocked during
development, as long as mock outputs are explicitly labeled as mock.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.schemas.analysis import (
    AIModelResult,
    AnalysisResponse,
    ClassicalResult,
    ImageInfo,
    MetadataResult,
    ModuleStatus,
    PersonResult,
)


class PersonAgeOutput(BaseModel):
    """Combined return object for K3's PersonAgeService (US-05 + US-06)."""

    model_config = ConfigDict(extra="forbid")

    status: ModuleStatus
    persons: list[PersonResult] = Field(default_factory=list)
    person_count: int | None = Field(default=None, ge=0)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_output(self) -> PersonAgeOutput:
        if self.status in (ModuleStatus.UNAVAILABLE, ModuleStatus.ERROR):
            if self.person_count is not None or self.persons:
                raise ValueError(
                    "PersonAgeOutput must have person_count=None and persons=[] on error/unavailable."
                )
        elif self.person_count is not None and self.person_count != len(self.persons):
            raise ValueError("person_count must equal len(persons) when provided.")
        return self


@runtime_checkable
class MetadataAnalyzer(Protocol):
    """K1 (US-04): Extracts EXIF/XMP/PNG/provenance metadata and AI tag states."""

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> MetadataResult:
        ...


@runtime_checkable
class ClassicalForgeryAnalyzer(Protocol):
    """K2 (US-02): Classical keypoint/copy-move forgery analysis (ORB/SIFT/AKAZE)."""

    algorithm_name: str

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
        ...


@runtime_checkable
class AIForgeryAnalyzer(Protocol):
    """K2 (US-03): Single independent AI-based forgery classifier strategy."""

    model_name: str

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
        ...


@runtime_checkable
class PersonAgeAnalyzer(Protocol):
    """K3 (US-05 / US-06): Person detection, face matching, and approximate age estimation."""

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
        ...


@runtime_checkable
class AnalysisOrchestrator(Protocol):
    """K1: Coordinates validation and isolated execution of all module services."""

    def analyze(self, image_bytes: bytes, filename: str | None = None) -> AnalysisResponse:
        ...
