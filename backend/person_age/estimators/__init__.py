"""Yaş tahmini stratejileri ve yüz kırpma yardımcıları alt paketi."""

# Dış katmanlar için temel yaş tahmini bileşenleri dışa aktarılır
from backend.person_age.estimators.age_estimator import (
    OnnxAgeEstimator,
    build_age_estimate,
    crop_face_with_margin,
)

# Yalnızca kararlı yaş tahmini sınıfı ve yardımcılar dışa açılır
__all__ = [
    "OnnxAgeEstimator",
    "build_age_estimate",
    "crop_face_with_margin",
]
