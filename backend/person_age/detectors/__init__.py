"""Kişi ve yüz tespit dedektörleri alt paketi."""

# Dış katmanlar için temel kişi ve yüz dedektörü bileşenleri dışa aktarılır
from backend.person_age.detectors.face_detector import (
    YuNetFaceDetector,
    filter_and_clip_faces,
)
from backend.person_age.detectors.person_detector import (
    YOLOv8PersonDetector,
    filter_and_clip_detections,
)

# Yalnızca kararlı dedektör sınıfları ve filtre yardımcıları dışa açılır
__all__ = [
    "YOLOv8PersonDetector",
    "YuNetFaceDetector",
    "filter_and_clip_detections",
    "filter_and_clip_faces",
]
