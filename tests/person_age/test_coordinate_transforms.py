"""Kutu ölçekleme, ters koordinat dönüşümü, GIF ilk kare ve çok kişili testler."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from backend.person_age.config import PersonAgeConfig
from backend.person_age.estimators.age_estimator import build_age_estimate
from backend.person_age.geometry import compute_scaled_size, scale_box_to_original
from backend.person_age.schemas import (
    AgeEstimate,
    AgeStatus,
    FaceDetection,
    ModuleStatus,
    PersonDetection,
)
from backend.person_age.service import PersonAgeService


class _ScaledSpacePersonDetector:
    """Ölçeklenmiş görüntü boyutunu kaydedip sabit kişi kutusu döndüren dedektör."""

    def __init__(self, detections: list[PersonDetection]) -> None:
        # Test doğrulaması için dedektöre ulaşan girdi şekli saklanır
        self.received_shape: tuple[int, ...] | None = None
        self._detections = detections

    def detect(self, image_rgb: np.ndarray) -> list[PersonDetection]:
        """Gelen görüntünün boyutunu kaydeder ve ölçeklenmiş kutuları döndürür."""
        self.received_shape = image_rgb.shape
        return self._detections


class _ScaledSpaceFaceDetector:
    """Ölçeklenmiş görüntüde sabit yüz kutusu döndüren dedektör."""

    def __init__(self, faces: list[FaceDetection]) -> None:
        self._faces = faces

    def detect(self, image_rgb: np.ndarray) -> list[FaceDetection]:
        """Önceden tanımlı yüz kutularını döndürür."""
        return self._faces


class _CropRecordingAgeEstimator:
    """Yaş modeline gelen yüz kırpımlarının boyutlarını kaydeden test tahmincisi."""

    def __init__(self) -> None:
        # Kırpımın orijinal yüksek çözünürlükten alındığını doğrulamak için tutulur
        self.crop_shapes: list[tuple[int, ...]] = []

    def estimate(self, face_crop_rgb: np.ndarray) -> AgeEstimate:
        """Kırpım boyutunu kaydeder ve sabit yaş tahmini döndürür."""
        self.crop_shapes.append(face_crop_rgb.shape)
        return build_age_estimate(30)


def test_compute_scaled_size_preserves_aspect_ratio_and_validates() -> None:
    """En-boy oranı korunur; küçük görseller ve None ayarı dokunulmadan döner."""
    # Yatay 4000x3000 görsel 1280x960 boyutuna iner
    assert compute_scaled_size(4000, 3000, 1280) == (1280, 960)
    # Dikey 2000x4000 görsel 640x1280 boyutuna iner
    assert compute_scaled_size(2000, 4000, 1280) == (640, 1280)
    # Sınır altındaki görsel veya None ayarı orijinal boyutu korur
    assert compute_scaled_size(640, 480, 1280) == (640, 480)
    assert compute_scaled_size(4000, 3000, None) == (4000, 3000)

    # Geçersiz boyut ve geçersiz config sınırı ValueError üretir
    with pytest.raises(ValueError):
        compute_scaled_size(0, 480, 1280)
    with pytest.raises(ValueError):
        PersonAgeConfig(max_inference_side=0)


def test_scale_box_to_original_projects_and_clips_coordinates() -> None:
    """Ölçeklenmiş kutu orijinal piksel uzayına doğru biçimde geri taşınır."""
    # 4 kat küçültülmüş uzaydaki kutu 2560x1920 uzayına geri projekte edilir
    projected = scale_box_to_original(
        bbox=(100.0, 50.0, 200.0, 300.0),
        scale_x=4.0,
        scale_y=4.0,
        orig_width=2560,
        orig_height=1920,
    )
    assert projected == (400.0, 200.0, 800.0, 1200.0)


def test_service_projects_boxes_to_original_space_and_crops_high_res() -> None:
    """Büyük görselde kutular orijinal uzaya döner, yüz kırpımı yüksek çözünürlükten alınır."""
    # 2560x1920 görsel 640x480'e (4x) ölçeklenerek dedektörlere verilir
    high_res = np.zeros((1920, 2560, 3), dtype=np.uint8)
    person_det = _ScaledSpacePersonDetector(
        [PersonDetection(bbox=(50.0, 40.0, 150.0, 400.0), detection_score=0.91)]
    )
    face_det = _ScaledSpaceFaceDetector(
        [FaceDetection(bbox=(80.0, 60.0, 120.0, 110.0), confidence=0.95)]
    )
    age_est = _CropRecordingAgeEstimator()

    service = PersonAgeService(
        config=PersonAgeConfig(max_inference_side=640, face_crop_margin=0.0),
        person_detector=person_det,
        face_detector=face_det,
        age_estimator=age_est,
    )

    result = service.analyze(high_res)

    # Dedektör 640x480 kopyayı alırken çıktı kutusu 2560x1920 uzayında olmalıdır
    assert person_det.received_shape == (480, 640, 3)
    assert result.status == ModuleStatus.OK
    assert result.person_count == 1
    assert result.persons[0].bbox == [200.0, 160.0, 600.0, 1600.0]
    # Yüz kırpımı ölçeklenmiş 40x50 yerine orijinal 160x200 boyutunda olmalıdır
    assert age_est.crop_shapes == [(200, 160, 3)]


def test_service_handles_animated_gif_first_frame_and_adds_warning() -> None:
    """Çok kareli GIF'te ilk kare analiz edilir ve politika uyarısı eklenir."""
    # Bellekte 2 kareli gerçek bir GIF dosyası oluşturulur
    frame_1 = Image.new("RGB", (120, 100), color=(255, 0, 0))
    frame_2 = Image.new("RGB", (120, 100), color=(0, 0, 255))
    buffer = BytesIO()
    frame_1.save(buffer, format="GIF", save_all=True, append_images=[frame_2], duration=100)
    buffer.seek(0)

    with Image.open(buffer) as gif_img:
        # Servis 2 kareli GIF'i çökmeden ilk karesiyle analiz etmelidir
        service = PersonAgeService(
            person_detector=_ScaledSpacePersonDetector([]),
            face_detector=_ScaledSpaceFaceDetector([]),
            age_estimator=_CropRecordingAgeEstimator(),
        )
        result = service.analyze(gif_img)

    assert result.status == ModuleStatus.OK
    assert result.person_count == 0
    # GIF ilk kare politikası uyarı listesinde görünmelidir
    assert any("GIF" in w for w in result.warnings)


def test_service_summarizes_missing_faces_in_five_person_scene() -> None:
    """Beş kişili karma sahnede yüzsüz kişiler için özet uyarı üretilir."""
    persons = [
        # Yan yana dizilmiş beş kişi kutusu
        PersonDetection(bbox=(10.0 + i * 70.0, 20.0, 70.0 + i * 70.0, 240.0), detection_score=0.9)
        for i in range(5)
    ]
    faces = [
        # Yalnızca ilk 3 kişinin yüzü görünür olarak verilir
        FaceDetection(bbox=(25.0 + i * 70.0, 35.0, 55.0 + i * 70.0, 75.0), confidence=0.95)
        for i in range(3)
    ]

    service = PersonAgeService(
        person_detector=_ScaledSpacePersonDetector(persons),
        face_detector=_ScaledSpaceFaceDetector(faces),
        age_estimator=_CropRecordingAgeEstimator(),
    )
    result = service.analyze(np.zeros((280, 400, 3), dtype=np.uint8))

    # 3 kişi yaş almalı, 2 kişi null kalmalı ve özet uyarı eklenmelidir
    assert result.person_count == 5
    assert sum(1 for p in result.persons if p.age_status == AgeStatus.OK) == 3
    assert sum(1 for p in result.persons if p.age_status == AgeStatus.UNAVAILABLE) == 2
    assert any("5 kişiden 2'i" in w for w in result.warnings)
