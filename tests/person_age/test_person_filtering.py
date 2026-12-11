"""Kişi kutularının filtrelenmesi, kırpılması ve sayımı için white-box testleri."""

import numpy as np
import pytest

from backend.person_age.config import PersonAgeConfig
from backend.person_age.detectors.person_detector import filter_and_clip_detections
from backend.person_age.schemas import (
    AgeStatus,
    FaceDetection,
    ModuleStatus,
    PersonDetection,
)
from backend.person_age.service import PersonAgeService


class _StubPersonDetector:
    """Gerçek YOLO yerine kontrollü sahte kutular döndüren test dedektörü."""

    def __init__(self, detections: list[PersonDetection]) -> None:
        # Test senaryosunun verdiği tespit listesi saklanır
        self._detections = detections

    def detect(self, image_rgb: np.ndarray) -> list[PersonDetection]:
        """Önceden tanımlı tespit listesini doğrudan döndürür."""
        # Görüntü içeriğinden bağımsız sabit sahte çıktı döndürülür
        return self._detections


def test_filter_drops_low_confidence_and_keeps_boundary_score() -> None:
    """Eşik altındaki tespitler elenir; eşiğe eşit ve üstü korunur."""
    detections = [
        # Eşik altında kaldığı için elenmelidir
        PersonDetection(bbox=(10.0, 10.0, 60.0, 120.0), detection_score=0.49),
        # Tam eşik değerinde olduğu için korunmalıdır
        PersonDetection(bbox=(100.0, 20.0, 160.0, 150.0), detection_score=0.50),
        # Eşik üstünde olduğu için korunmalıdır
        PersonDetection(bbox=(200.0, 30.0, 260.0, 180.0), detection_score=0.92),
    ]

    # Filtre fonksiyonu 0.50 eşiğiyle çağrılır
    result = filter_and_clip_detections(
        detections=detections,
        image_width=640,
        image_height=480,
        confidence_threshold=0.50,
    )

    # Yalnızca eşik ve üzeri iki tespit kalmalıdır
    assert len(result) == 2
    assert [item.detection_score for item in result] == [0.5, 0.92]


def test_filter_clips_out_of_bounds_and_drops_tiny_or_outside_boxes() -> None:
    """Görüntü dışına taşan kutular kırpılır; tamamen dışarıda veya minik kutular atılır."""
    detections = [
        # Negatif başlangıç ve taşan bitiş koordinatları kırpılmalıdır
        PersonDetection(bbox=(-15.0, -5.0, 120.0, 500.0), detection_score=0.88),
        # Görüntü alanının tamamen dışında kaldığı için elenmelidir
        PersonDetection(bbox=(700.0, 10.0, 750.0, 100.0), detection_score=0.95),
        # 2 pikselden küçük genişlik gürültüsü elenmelidir
        PersonDetection(bbox=(50.0, 50.0, 51.0, 100.0), detection_score=0.90),
    ]

    # Kırpma ve boyut elemesi birlikte doğrulanır
    result = filter_and_clip_detections(
        detections=detections,
        image_width=640,
        image_height=480,
        confidence_threshold=0.50,
        min_box_size_px=2.0,
    )

    # Sadece kırpılmış geçerli ilk kutu kalmalıdır
    assert len(result) == 1
    assert result[0].bbox == (0.0, 0.0, 120.0, 480.0)


def test_filter_sorts_persons_left_to_right() -> None:
    """Kişi numaralarının tutarlı olması için kutular soldan sağa sıralanır."""
    # Kasten karışık sırada üç kişi kutusu tanımlanır
    detections = [
        PersonDetection(bbox=(300.0, 40.0, 380.0, 220.0), detection_score=0.85),
        PersonDetection(bbox=(40.0, 50.0, 110.0, 210.0), detection_score=0.80),
        PersonDetection(bbox=(170.0, 30.0, 240.0, 200.0), detection_score=0.91),
    ]

    result = filter_and_clip_detections(
        detections=detections,
        image_width=640,
        image_height=480,
        confidence_threshold=0.50,
    )

    # Sıralama x1 koordinatına göre artan düzende olmalıdır
    assert [item.bbox[0] for item in result] == [40.0, 170.0, 300.0]


def test_filter_and_schema_reject_invalid_dimensions_and_bboxes() -> None:
    """Geçersiz görüntü boyutları ve ters koordinatlı kutular ValueError üretir."""
    # Sıfır genişlikte filtre erken hata fırlatmalıdır
    with pytest.raises(ValueError):
        filter_and_clip_detections(
            detections=[],
            image_width=0,
            image_height=480,
            confidence_threshold=0.50,
        )

    # x2 <= x1 olan ters koordinat şema düzeyinde reddedilmelidir
    with pytest.raises(ValueError):
        PersonDetection(bbox=(100.0, 10.0, 80.0, 100.0), detection_score=0.8)

    # Yüz kutusu şeması da aynı koordinat kuralını uygulamalıdır
    with pytest.raises(ValueError):
        FaceDetection(bbox=(10.0, 50.0, 50.0, 20.0), confidence=0.9)


@pytest.mark.parametrize(
    "detections,expected_count",
    [
        # 0 kişili senaryo
        ([], 0),
        # 1 kişili senaryo
        ([PersonDetection(bbox=(20.0, 20.0, 90.0, 180.0), detection_score=0.82)], 1),
        # 3 kişili senaryo
        (
            [
                PersonDetection(bbox=(10.0, 20.0, 70.0, 160.0), detection_score=0.81),
                PersonDetection(bbox=(120.0, 25.0, 180.0, 170.0), detection_score=0.77),
                PersonDetection(bbox=(240.0, 30.0, 310.0, 190.0), detection_score=0.90),
            ],
            3,
        ),
    ],
)
def test_service_counts_zero_one_and_multiple_persons(
    detections: list[PersonDetection],
    expected_count: int,
) -> None:
    """Servis 0, 1 ve 3 kişili durumlarda doğru sayı ve kişi öğesi üretir."""
    # Yapay test görüntüsü üzerinden servis çağrısı yapılır
    dummy_image = np.zeros((240, 320, 3), dtype=np.uint8)
    service = PersonAgeService(
        config=PersonAgeConfig(person_confidence_threshold=0.50),
        person_detector=_StubPersonDetector(detections),
    )

    result = service.analyze(dummy_image)

    # Sayım ve öğe uzunluğu beklenen değerle birebir eşleşmelidir
    assert result.status == ModuleStatus.OK
    assert result.person_count == expected_count
    assert len(result.persons) == expected_count
    # Faz 1'de yaş adımı kapalı olduğu için tüm yaş alanları null/unavailable kalır
    for index, person in enumerate(result.persons, start=1):
        assert person.id == index
        assert person.age_estimate is None
        assert person.age_status == AgeStatus.UNAVAILABLE
