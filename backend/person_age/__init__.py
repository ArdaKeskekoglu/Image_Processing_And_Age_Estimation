"""Kişi tespiti ve yaş tahmini modülü (K3 — US-05 ve US-06)."""

# Dış katmanların doğrudan erişeceği temel yapı taşları içe aktarılır
from backend.person_age.adapter import K1PersonAgeAnalyzer, create_person_age_analyzer
from backend.person_age.config import PersonAgeConfig
from backend.person_age.evaluation import (
    EvaluationSample,
    EvaluationSummary,
    SampleEvaluation,
    evaluate_dataset,
    evaluate_sample,
    format_evaluation_report,
)
from backend.person_age.interfaces import AgeEstimator, FaceDetector, PersonDetector
from backend.person_age.matcher import FaceMatchResult, match_faces_to_persons
from backend.person_age.model_registry import ModelRegistry
from backend.person_age.schemas import (
    AgeEstimate,
    AgeStatus,
    FaceDetection,
    ModuleStatus,
    PersonAgeItem,
    PersonAgeResult,
    PersonDetection,
)
from backend.person_age.service import PersonAgeService

# Paket yıldız (*) importlarında yalnızca kararlı API dışa aktarılır
# İç yardımcı fonksiyonlar gizli tutularak modül sınırı korunur
__all__ = [
    "AgeEstimate",
    "AgeEstimator",
    "AgeStatus",
    "EvaluationSample",
    "EvaluationSummary",
    "FaceDetection",
    "FaceDetector",
    "FaceMatchResult",
    "K1PersonAgeAnalyzer",
    "ModelRegistry",
    "ModuleStatus",
    "PersonAgeConfig",
    "PersonAgeItem",
    "PersonAgeResult",
    "PersonAgeService",
    "PersonDetection",
    "PersonDetector",
    "SampleEvaluation",
    "create_person_age_analyzer",
    "evaluate_dataset",
    "evaluate_sample",
    "format_evaluation_report",
    "match_faces_to_persons",
]
