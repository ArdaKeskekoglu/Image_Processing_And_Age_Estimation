"""Kalabalık sahneler, yüzsüz gruplar ve ardışık çağrı kararlılığı testleri."""

import numpy as np

from backend.person_age.estimators.age_estimator import build_age_estimate
from backend.person_age.schemas import (
    AgeEstimate,
    AgeStatus,
    FaceDetection,
    ModuleStatus,
    PersonDetection,
)
from backend.person_age.service import PersonAgeService


class _CrowdPersonDetector:
    """Kalabalık sahnede çoklu kişi kutusu üreten test dedektörü."""

    def __init__(self, count: int) -> None:
        # İstenen sayıda yan yana kişi kutusu üretilecek şekilde ayarlanır
        self._count = count

    def detect(self, image_rgb: np.ndarray) -> list[PersonDetection]:
        """`count` adet çakışmayan kişi kutusu döndürür."""
        # Kalabalık sahne için her kişi eşit aralıkla yerleştirilir
        return [
            PersonDetection(
                bbox=(10.0 + idx * 80.0, 20.0, 75.0 + idx * 80.0, 260.0),
                detection_score=0.88,
            )
            for idx in range(self._count)
        ]


class _PartialCrowdFaceDetector:
    """Kalabalıktaki kişilerin yalnızca bir alt kümesi için yüz döndüren dedektör."""

    def __init__(self, visible_indices: set[int]) -> None:
        # Yalnızca indeksleri verilen kişiler yüzlü kabul edilir
        self._visible_indices = visible_indices

    def detect(self, image_rgb: np.ndarray) -> list[FaceDetection]:
        """Seçili indekslerdeki kişilerin üst bölgesinde yüz kutusu üretir."""
        faces: list[FaceDetection] = []
        for idx in sorted(self._visible_indices):
            # Yüz kutusu ilgili kişinin üst orta alanına konumlandırılır
            x1 = 22.0 + idx * 80.0
            faces.append(FaceDetection(bbox=(x1, 35.0, x1 + 40.0, 85.0), confidence=0.93))
        return faces


class _IndexedAgeEstimator:
    """Her çağrıda sırayla farklı yaş değeri üreten test tahmincisi."""

    def __init__(self) -> None:
        # Ardışık yüz çağrılarını izlemek için sayaç tutulur
        self.calls = 0

    def estimate(self, face_crop_rgb: np.ndarray) -> AgeEstimate:
        """Çağrı sırasına göre yaş üretir."""
        # Her yeni yüzde çağrı sayacı artırılarak benzersiz yaş döndürülür
        self.calls += 1
        return build_age_estimate(20 + self.calls * 3)


def test_crowd_scene_with_twelve_persons_and_mixed_faces() -> None:
    """12 kişilik kalabalık sahnede 5 yüzlü kişi yaş alır, 7 yüzsüz kişi null kalır."""
    # Yalnızca 5 kişinin yüzü görünür olacak şekilde küme tanımlanır
    visible_set = {0, 2, 5, 8, 11}
    age_estimator = _IndexedAgeEstimator()
    service = PersonAgeService(
        person_detector=_CrowdPersonDetector(count=12),
        face_detector=_PartialCrowdFaceDetector(visible_indices=visible_set),
        age_estimator=age_estimator,
    )

    # 12 kişiyi sığdıracak genişlikte sentetik sahne oluşturulur
    crowd_image = np.zeros((300, 1020, 3), dtype=np.uint8)
    result = service.analyze(crowd_image)

    # Tüm 12 kişi sayılmalı, yalnızca yüzlü 5 kişi için yaş çağrılmalıdır
    assert result.status == ModuleStatus.OK
    assert result.person_count == 12
    assert age_estimator.calls == 5
    for idx, item in enumerate(result.persons):
        # Yüzü görünen ve görünmeyen kişilerin yaş durumları tek tek doğrulanır
        if idx in visible_set:
            assert item.age_status == AgeStatus.OK
            assert item.age_estimate is not None
        else:
            assert item.age_status == AgeStatus.UNAVAILABLE
            assert item.age_estimate is None


def test_all_back_turned_crowd_returns_zero_age_calls() -> None:
    """Kalabalıkta kimsenin yüzü görünmüyorsa tümü sayılır ama yaş modeli çalışmaz."""
    age_estimator = _IndexedAgeEstimator()
    # 8 kişilik kalabalıkta hiç yüz bulunmayan durum hazırlanır
    service = PersonAgeService(
        person_detector=_CrowdPersonDetector(count=8),
        face_detector=_PartialCrowdFaceDetector(visible_indices=set()),
        age_estimator=age_estimator,
    )

    result = service.analyze(np.zeros((300, 700, 3), dtype=np.uint8))

    # Yaş modeli 0 kez çağrılmalı ve tüm yaş alanları null kalmalıdır
    assert result.status == ModuleStatus.OK
    assert result.person_count == 8
    assert age_estimator.calls == 0
    assert all(p.age_estimate is None and p.age_status == AgeStatus.UNAVAILABLE for p in result.persons)


def test_sequential_calls_remain_stateless_and_consistent() -> None:
    """Ardışık analiz çağrıları arasında durum sızıntısı olmaz."""
    service = PersonAgeService(
        person_detector=_CrowdPersonDetector(count=3),
        face_detector=_PartialCrowdFaceDetector(visible_indices={0, 1, 2}),
        age_estimator=_IndexedAgeEstimator(),
    )
    frame = np.zeros((300, 300, 3), dtype=np.uint8)

    # Aynı servis nesnesi art arda çağrıldığında tutarlı kişi kimlikleri üretir
    first = service.analyze(frame)
    second = service.analyze(frame)

    # İkinci çağrı birinci çağrının sonuçlarını bozmamalıdır
    assert first.person_count == second.person_count == 3
    assert [p.id for p in first.persons] == [p.id for p in second.persons] == [1, 2, 3]
    assert [p.bbox for p in first.persons] == [p.bbox for p in second.persons]
