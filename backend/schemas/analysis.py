"""Common API contract schemas (v1 proposal for Phase 0 / P0-K1).

Aligned with docs/01-gereksinimler.md, docs/03-teknik-mimari.md, and
docs/10-api-sozlesmesi.md. Breaking changes require team approval.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB
DEFAULT_MAX_MEGAPIXELS: float = 20.0
SUPPORTED_IMAGE_FORMATS: tuple[str, ...] = ("JPEG", "PNG", "GIF")
OPTIONAL_IMAGE_FORMATS: tuple[str, ...] = ("WEBP",)

BoundingBox = tuple[float, float, float, float]


def _validate_bbox(bbox: BoundingBox, field_name: str = "bbox") -> BoundingBox:
    x1, y1, x2, y2 = bbox
    if x1 < 0 or y1 < 0:
        raise ValueError(f"{field_name} coordinates must be non-negative: {bbox}")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{field_name} must satisfy x2 > x1 and y2 > y1: {bbox}")
    return bbox


class ModuleStatus(StrEnum):
    """Standard status values shared across all analysis modules."""

    OK = "ok"
    UNCERTAIN = "uncertain"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class MetadataTagState(StrEnum):
    """Explicit separation between AI tag presence, absence, and unreadable metadata."""

    FOUND = "found"
    NOT_FOUND = "not_found"
    UNREADABLE = "unreadable"


class ErrorCode(StrEnum):
    """Machine-readable API error codes for HTTP 400 / 413 / 415 / 500."""

    INVALID_IMAGE = "INVALID_IMAGE"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    IMAGE_RESOLUTION_EXCEEDED = "IMAGE_RESOLUTION_EXCEEDED"
    UNSUPPORTED_MEDIA_TYPE = "UNSUPPORTED_MEDIA_TYPE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ImageInfo(BaseModel):
    """Validated image properties derived from actual file content (not extension)."""

    model_config = ConfigDict(extra="forbid")

    format: str = Field(..., min_length=1, description="Detected image format, e.g. JPEG, PNG, GIF.")
    width: int = Field(..., gt=0, description="Original image width in pixels.")
    height: int = Field(..., gt=0, description="Original image height in pixels.")
    file_size_bytes: int | None = Field(default=None, ge=0, description="Uploaded payload size in bytes.")
    is_animated: bool = Field(default=False, description="True if input image has multiple frames (e.g. animated GIF).")
    frame_analyzed: int | None = Field(
        default=None,
        ge=0,
        description="Zero-based index of analyzed frame when animated (0 for first-frame policy).",
    )
    frame_policy_note: str | None = Field(
        default=None,
        description="Human-readable disclosure of frame policy (e.g. GIF first frame only).",
    )

    @property
    def megapixels(self) -> float:
        return (self.width * self.height) / 1_000_000.0


class MetadataFinding(BaseModel):
    """Single metadata field/value finding (EXIF, XMP, PNG text chunk, C2PA/provenance)."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(..., min_length=1, description="Metadata container, e.g. EXIF, XMP, PNG_TEXT, C2PA.")
    field: str = Field(..., min_length=1, description="Tag or key name.")
    value: str = Field(..., description="Observed metadata value as text.")
    is_ai_tag: bool = Field(
        default=False,
        description="True when this field indicates AI generation/editing software or provenance.",
    )


class MetadataResult(BaseModel):
    """Result block for US-04 metadata & AI tag inspection."""

    model_config = ConfigDict(extra="forbid")

    status: ModuleStatus
    findings: list[MetadataFinding] = Field(default_factory=list)
    tag_state: MetadataTagState | None = Field(
        default=None,
        description="Distinguishes found, not_found (not proof of authenticity), and unreadable.",
    )
    message: str | None = Field(default=None, description="User-facing summary with uncertainty disclaimer.")
    error_detail: str | None = Field(default=None, description="Safe error note when status is error/unavailable.")

    @model_validator(mode="after")
    def validate_tag_state_consistency(self) -> MetadataResult:
        if self.tag_state == MetadataTagState.FOUND and not any(f.is_ai_tag for f in self.findings):
            raise ValueError("tag_state='found' requires at least one MetadataFinding with is_ai_tag=True.")
        if self.tag_state == MetadataTagState.UNREADABLE and self.status == ModuleStatus.OK:
            raise ValueError("tag_state='unreadable' cannot be paired with status='ok'.")
        return self


class ClassicalFinding(BaseModel):
    """Single evidence item for classical copy-move / keypoint forgery analysis (US-02)."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(..., min_length=1)
    bbox: BoundingBox | None = Field(
        default=None,
        description="Optional [x1, y1, x2, y2] suspicious region in original pixel coordinates.",
    )
    match_count: int | None = Field(default=None, ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_region_bbox(self) -> ClassicalFinding:
        if self.bbox is not None:
            _validate_bbox(self.bbox, "classical.finding.bbox")
        return self


class ClassicalResult(BaseModel):
    """Result block for US-02 classical feature-matching forgery analysis."""

    model_config = ConfigDict(extra="forbid")

    status: ModuleStatus
    findings: list[ClassicalFinding] = Field(default_factory=list)
    algorithm: str | None = Field(default=None, description="Algorithm name, e.g. ORB, SIFT, AKAZE.")
    keypoint_count: int | None = Field(default=None, ge=0)
    match_count: int | None = Field(default=None, ge=0)
    message: str | None = Field(default=None)
    error_detail: str | None = Field(default=None)


class AIModelResult(BaseModel):
    """Result item for one independent AI forgery classifier (US-03)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, description="Model identifier/display name.")
    status: ModuleStatus
    score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Normalized model score in [0.0, 1.0]; meaning must be documented per model.",
    )
    label: str | None = Field(default=None, description="Human-readable label (never presented as absolute proof).")
    score_meaning: str | None = Field(
        default=None,
        description="Explanation of what score represents and threshold scope.",
    )
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    model_version: str | None = Field(default=None)
    error_detail: str | None = Field(default=None)

    @model_validator(mode="after")
    def validate_unavailable_or_error_payload(self) -> AIModelResult:
        if self.status in (ModuleStatus.UNAVAILABLE, ModuleStatus.ERROR):
            if self.score is not None or self.label is not None:
                raise ValueError("AIModelResult with status 'unavailable' or 'error' must have score=None and label=None.")
        return self


class AgeEstimate(BaseModel):
    """Approximate age estimate representation (US-06). Not for identity, access, or legal decisions."""

    model_config = ConfigDict(extra="forbid")

    estimated_age: float | None = Field(default=None, ge=0.0, le=120.0)
    range_min: int | None = Field(default=None, ge=0, le=120)
    range_max: int | None = Field(default=None, ge=0, le=120)
    unit: Literal["years"] = "years"

    @model_validator(mode="after")
    def validate_age_values(self) -> AgeEstimate:
        has_point = self.estimated_age is not None
        has_range = self.range_min is not None or self.range_max is not None
        if not has_point and not has_range:
            raise ValueError("AgeEstimate requires estimated_age or a (range_min, range_max) interval.")
        if (self.range_min is None) != (self.range_max is None):
            raise ValueError("range_min and range_max must either both be set or both be None.")
        if self.range_min is not None and self.range_max is not None and self.range_min > self.range_max:
            raise ValueError("range_min must be less than or equal to range_max.")
        return self


class PersonResult(BaseModel):
    """Detected person bounding box and optional linked approximate age estimate (US-05 / US-06)."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(..., ge=1, description="Temporary per-image sequence number (not personal identity).")
    bbox: BoundingBox = Field(..., description="[x1, y1, x2, y2] in original image pixel coordinates.")
    detection_score: float = Field(..., ge=0.0, le=1.0)
    age_estimate: AgeEstimate | None = Field(
        default=None,
        description="Approximate age or range when a face is matched; None when face is missing/uncertain.",
    )
    age_status: ModuleStatus
    face_bbox: BoundingBox | None = Field(
        default=None,
        description="Optional matched face [x1, y1, x2, y2] in original image pixel coordinates.",
    )

    @model_validator(mode="after")
    def validate_person_fields(self) -> PersonResult:
        _validate_bbox(self.bbox, "person.bbox")
        if self.face_bbox is not None:
            _validate_bbox(self.face_bbox, "person.face_bbox")
        if self.age_status in (ModuleStatus.UNAVAILABLE, ModuleStatus.ERROR) and self.age_estimate is not None:
            raise ValueError("age_estimate must be None when age_status is 'unavailable' or 'error'.")
        return self


class AnalysisResponse(BaseModel):
    """Unified response contract for POST /api/analyze."""

    model_config = ConfigDict(extra="forbid")

    analysis_id: str = Field(..., min_length=1)
    image_info: ImageInfo
    metadata: MetadataResult
    classical: ClassicalResult
    ai_models: list[AIModelResult] = Field(default_factory=list)
    persons: list[PersonResult] = Field(default_factory=list)
    person_count: int | None = Field(
        default=None,
        ge=0,
        description="Detected person count when US-05 succeeded; None when detection failed/unavailable (never 0 on failure).",
    )
    person_detection_status: ModuleStatus | None = Field(
        default=None,
        description="Optional explicit status for person detection (US-05).",
    )
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_cross_field_invariants(self) -> AnalysisResponse:
        # Person count vs persons list consistency
        if self.person_count is None:
            if self.persons:
                raise ValueError("persons must be empty when person_count is None (person detection failed/unavailable).")
        else:
            if self.person_count != len(self.persons):
                raise ValueError(
                    f"person_count ({self.person_count}) must match len(persons) ({len(self.persons)})."
                )
            if self.person_detection_status in (ModuleStatus.UNAVAILABLE, ModuleStatus.ERROR):
                raise ValueError(
                    "person_count must be None when person_detection_status is 'unavailable' or 'error'."
                )

        # Unique temporary sequence IDs and original pixel-space bounds check
        seen_ids: set[int] = set()
        max_w = float(self.image_info.width)
        max_h = float(self.image_info.height)
        for person in self.persons:
            if person.id in seen_ids:
                raise ValueError(f"Duplicate person id detected: {person.id}")
            seen_ids.add(person.id)
            x1, y1, x2, y2 = person.bbox
            if x2 > max_w or y2 > max_h:
                raise ValueError(
                    f"person.bbox {person.bbox} exceeds image bounds ({self.image_info.width}x{self.image_info.height})."
                )
            if person.face_bbox is not None:
                fx1, fy1, fx2, fy2 = person.face_bbox
                if fx2 > max_w or fy2 > max_h:
                    raise ValueError(
                        f"person.face_bbox {person.face_bbox} exceeds image bounds "
                        f"({self.image_info.width}x{self.image_info.height})."
                    )

        for finding in self.classical.findings:
            if finding.bbox is not None:
                cx1, cy1, cx2, cy2 = finding.bbox
                if cx2 > max_w or cy2 > max_h:
                    raise ValueError(
                        f"classical.finding.bbox {finding.bbox} exceeds image bounds "
                        f"({self.image_info.width}x{self.image_info.height})."
                    )

        return self


class HealthResponse(BaseModel):
    """Response contract for GET /health."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded", "error"]
    service: str = Field(..., min_length=1)
    version: str = Field(..., min_length=1)
    modules: dict[str, ModuleStatus] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Standard error payload for HTTP 400 / 413 / 415 / 500."""

    model_config = ConfigDict(extra="forbid")

    error_code: ErrorCode
    message: str = Field(..., min_length=1)
    detail: str | None = None
    analysis_id: str | None = None
