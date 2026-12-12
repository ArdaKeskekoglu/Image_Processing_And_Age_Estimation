"""Yaş tahmini akışı, çağrı atlama ve hata izolasyonu white-box testleri."""

from pathlib import Path

import numpy as np
import pytest

from backend.person_age.config import PersonAgeConfig
from backend.person_age.detectors.face_detector import YuNetFaceDetector
from backend.person_age.estimators.age_estimator import (
    OnnxAgeEstimator,
    build_age_estimate,
)
from backend.person_age.model_registry import ModelRegistry
from backend.person_age.schemas import (
    AgeEstimate,
    AgeStatus,
    FaceDetection,
    ModuleStatus,
    PersonDetection,
)
from backend.person_age.service import PersonAgeService


class _StubPersonDetector:
    """Sabit kişi kutuları döndüren test dedektörü."""

    def __init__(self, detections: list[PersonDetection]) -> None:
        # Test senaryosu için sabit kişi kutuları saklanır
        self._detections = detections

    def detect(self, image_rgb: np.ndarray) -> list[PersonDetection]:
        """Önceden tanımlı kişi kutularını döndürür."""
        # Gerçek YOLO çağrısı olmadan sahte tespitler döner
        return self._detections


class _StubFaceDetector:
    """Sabit yüz kutuları döndüren veya hata fırlatan test yüz dedektörü."""

    def __init__(self, faces: list[FaceDetection] | None = None, should_fail: bool = False) -> None:
        # İsteğe bağlı sabit yüz kutuları ve hata bayrağı tutulur
        self._faces = faces or []
        self._should_fail = should_fail

    def detect(self, image_rgb: np.ndarray) -> list[FaceDetection]:
        """Yapılandırmaya göre yüz listesi döndürür veya istisna üretir."""
        # Hata senaryosu etkinse yapay çalışma zamanı hatası fırlatılır
        if self._should_fail:
            raise RuntimeError("Simüle edilmiş yüz dedektörü hatası")
        return self._faces


class _SpyAgeEstimator:
    """Yaş modelinin kaç kez çağrıldığını sayan casus (spy) tahminci."""

    def __init__(self, ages: list[int] | None = None, fail_on_call: int | None = None) -> None:
        # Çağrı sayısı yüzsüz senaryoda sıfır kaldığını kanıtlamak için tutulur
        self.call_count = 0
        self._ages = ages or [28]
        self._fail_on_call = fail_on_call

    def estimate(self, face_crop_rgb: np.ndarray) -> AgeEstimate:
        """Çağrı sayacını artırır; istenirse belirli çağrıda hata fırlatır."""
        self.call_count += 1
        # Kısmi hata izolasyonunu test etmek için seçilen çağrıda hata üretilir
        if self._fail_on_call == self.call_count:
            raise RuntimeError("Simüle edilmiş yaş modeli hatası")
        # Liste uzunluğunu aşan çağrılarda son yaş değeri güvenli biçimde seçilir
        age_val = self._ages[min(self.call_count - 1, len(self._ages) - 1)]
        return build_age_estimate(age_val)


def test_age_estimator_is_skipped_when_no_face_is_detected() -> None:
    """Yüz yoksa kişi sayılır ama yaş tahmin modeli hiç çağrılmaz (T12 mantığı)."""
    spy_age = _SpyAgeEstimator()
    # Tek kişilik sahnede yüz dedektörü boş liste döndürecek şekilde bağlanır
    service = PersonAgeService(
        person_detector=_StubPersonDetector(
            [PersonDetection(bbox=(20.0, 20.0, 140.0, 280.0), detection_score=0.91)]
        ),
        face_detector=_StubFaceDetector(faces=[]),
        age_estimator=spy_age,
    )

    result = service.analyze(np.zeros((320, 320, 3), dtype=np.uint8))

    # Kişi sayımı korunur; yaş çağrı sayısı kesinlikle 0 olmalıdır
    assert result.status == ModuleStatus.OK
    assert result.person_count == 1
    assert result.persons[0].age_estimate is None
    assert result.persons[0].age_status == AgeStatus.UNAVAILABLE
    assert spy_age.call_count == 0


def test_age_estimator_is_skipped_when_face_crop_too_small_or_uncertain() -> None:
    """Çok küçük yüz kırpımında ve belirsiz eşleşmede yaş modeli çağrılmaz."""
    spy_age = _SpyAgeEstimator()
    # Minimum yüz boyutu 30 piksel üstü şartıyla 12x12 yüz reddedilmelidir
    config = PersonAgeConfig(min_face_size_px=30.0, face_crop_margin=0.0)
    service = PersonAgeService(
        config=config,
        person_detector=_StubPersonDetector(
            [PersonDetection(bbox=(20.0, 20.0, 140.0, 260.0), detection_score=0.90)]
        ),
        face_detector=_StubFaceDetector(
            faces=[FaceDetection(bbox=(60.0, 40.0, 72.0, 52.0), confidence=0.92)]
        ),
        age_estimator=spy_age,
    )

    result = service.analyze(np.zeros((300, 300, 3), dtype=np.uint8))

    # Küçük yüz çözünürlüğü belirsiz kabul edilip tahmin atlanmalıdır
    assert result.person_count == 1
    assert result.persons[0].age_estimate is None
    assert result.persons[0].age_status == AgeStatus.UNCERTAIN
    assert spy_age.call_count == 0


def test_age_pipeline_estimates_two_visible_faces_and_handles_mixed_scene() -> None:
    """İki görünür yüz tahmin edilir; arkası dönük kişi null kalır (T11 & T12 akışı)."""
    spy_age = _SpyAgeEstimator(ages=[26, 41])
    # Üç kişiden yalnızca ilk ikisinin yüzü görünür olarak kurgulanır
    service = PersonAgeService(
        person_detector=_StubPersonDetector(
            [
                PersonDetection(bbox=(10.0, 20.0, 110.0, 260.0), detection_score=0.93),
                PersonDetection(bbox=(130.0, 20.0, 230.0, 260.0), detection_score=0.90),
                PersonDetection(bbox=(250.0, 20.0, 350.0, 260.0), detection_score=0.86),
            ]
        ),
        face_detector=_StubFaceDetector(
            faces=[
                FaceDetection(bbox=(35.0, 35.0, 85.0, 95.0), confidence=0.96),
                FaceDetection(bbox=(155.0, 35.0, 205.0, 95.0), confidence=0.94),
            ]
        ),
        age_estimator=spy_age,
    )

    result = service.analyze(np.zeros((300, 380, 3), dtype=np.uint8))

    # Yalnızca yüzü görünen 2 kişi için yaş modeli çağrılmalıdır
    assert result.status == ModuleStatus.OK
    assert result.person_count == 3
    assert spy_age.call_count == 2
    assert result.persons[0].age_status == AgeStatus.OK
    assert result.persons[0].age_estimate.value == 26
    assert result.persons[1].age_estimate.value == 41
    # Üçüncü kişi sayılır fakat yüzsüz olduğu için yaşı null kalır
    assert result.persons[2].age_status == AgeStatus.UNAVAILABLE
    assert result.persons[2].age_estimate is None


def test_face_and_age_errors_preserve_person_count_without_crashing() -> None:
    """Yüz veya tekil yaş hatasında kişi sayımı ve diğer yaşlar korunur."""
    # Senaryo A: Yüz dedektörü çökerse kişi sayısı yine korunur
    face_fail_service = PersonAgeService(
        person_detector=_StubPersonDetector(
            [PersonDetection(bbox=(20.0, 20.0, 120.0, 240.0), detection_score=0.91)]
        ),
        face_detector=_StubFaceDetector(should_fail=True),
        age_estimator=_SpyAgeEstimator(),
    )
    res_a = face_fail_service.analyze(np.zeros((280, 280, 3), dtype=np.uint8))
    # Modül çökmeden ERROR durumunu ilgili kişinin yaş alanına yansıtır
    assert res_a.status == ModuleStatus.OK
    assert res_a.person_count == 1
    assert res_a.persons[0].age_status == AgeStatus.ERROR

    # Senaryo B: İki yüzden birincisi hata verirse ikincinin tahmini yine üretilir
    spy_partial = _SpyAgeEstimator(ages=[30, 35], fail_on_call=1)
    # İki görünür yüz içeren çift kişili sahne kurulur
    partial_fail_service = PersonAgeService(
        person_detector=_StubPersonDetector(
            [
                PersonDetection(bbox=(10.0, 20.0, 110.0, 240.0), detection_score=0.92),
                PersonDetection(bbox=(140.0, 20.0, 240.0, 240.0), detection_score=0.91),
            ]
        ),
        face_detector=_StubFaceDetector(
            faces=[
                FaceDetection(bbox=(35.0, 35.0, 85.0, 95.0), confidence=0.95),
                FaceDetection(bbox=(165.0, 35.0, 215.0, 95.0), confidence=0.94),
            ]
        ),
        age_estimator=spy_partial,
    )
    # Birinci yüz hatasına rağmen ikinci yüzün sonucu hesaplanmalıdır
    res_b = partial_fail_service.analyze(np.zeros((280, 280, 3), dtype=np.uint8))
    # Birinci kişinin hatası ikinci kişinin yaş tahminini gizlememelidir
    assert res_b.person_count == 2
    assert res_b.persons[0].age_status == AgeStatus.ERROR
    assert res_b.persons[0].age_estimate is None
    assert res_b.persons[1].age_status == AgeStatus.OK
    assert res_b.persons[1].age_estimate.value == 35


def test_missing_face_and_age_weights_are_isolated_safely(tmp_path: Path) -> None:
    """Eksik YuNet veya ONNX yaş ağırlığında servis çökmez."""
    # Önceki testlerin Singleton önbelleği sıfırlanır
    ModelRegistry().clear()
    missing_face = tmp_path / "missing_yunet.onnx"
    missing_age = tmp_path / "missing_age.onnx"
    # Mevcut olmayan model dosyalarıyla hata izolasyonu sınanır
    config = PersonAgeConfig(
        face_model_path=str(missing_face),
        age_model_path=str(missing_age),
    )

    # Açıkça verilen eksik YuNet ağırlığı güvenli biçimde ERROR olarak yakalanır
    service = PersonAgeService(
        config=config,
        person_detector=_StubPersonDetector(
            [PersonDetection(bbox=(20.0, 20.0, 120.0, 240.0), detection_score=0.91)]
        ),
        face_detector=YuNetFaceDetector(config=config),
        age_estimator=OnnxAgeEstimator(config=config),
    )
    # Eksik ağırlığa rağmen kişi sayımı tamamlanır
    res = service.analyze(np.zeros((280, 280, 3), dtype=np.uint8))
    # Yüz dedektörü hatasına rağmen kişi sayısı 1 olarak korunmalıdır
    assert res.status == ModuleStatus.OK
    assert res.person_count == 1
    assert res.persons[0].age_status == AgeStatus.ERROR

    # Eksik ONNX yaş dosyası tek başına çağrıldığında açıklayıcı RuntimeError üretir
    with pytest.raises(RuntimeError):
        # Dosya yokluğunda sessizce None yerine hata fırlatılması beklenir
        OnnxAgeEstimator(config=config).estimate(np.zeros((64, 64, 3), dtype=np.uint8))


def test_build_age_estimate_clamps_range_bounds() -> None:
    """Yaş aralığı 0–110 sınırlarına sıkıştırılır."""
    # Alt sınır (0) ve normal yetişkin aralığı doğrulanır
    young = build_age_estimate(2.4, margin_years=5)
    adult = build_age_estimate(29.6, margin_years=5)
    # Üst sınır (110) taşması da güvenli biçimde kırpılmalıdır
    elderly = build_age_estimate(112.0, margin_years=5)

    # Yuvarlanmış nokta değerler ve aralık metinleri kontrol edilir
    assert young.value == 2
    assert young.range == "0-7"
    assert adult.value == 30
    assert adult.range == "25-35"
    assert elderly.value == 110
    assert elderly.range == "105-110"


def test_vit_age_estimator_weighted_prediction(tmp_path) -> None:
    """ViT yaş tahmincisi 9 sınıf olasılığından beklenen tam yaş ve aralık üretir."""
    import torch

    from backend.person_age.estimators.age_estimator import ViTAgeEstimator
    from backend.person_age.model_registry import ModelRegistry

    # Sahte işlemci ve 20-29 sınıfına yüksek ağırlık veren sahte ViT modeli hazırlanır
    class _FakeProcessor:
        def __call__(self, images, return_tensors="pt"):
            return {"pixel_values": torch.zeros((1, 3, 224, 224))}

    class _FakeModel:
        def __call__(self, **kwargs):
            # İndeks 3 ('20-29', orta nokta 24.5) baskın olacak şekilde logit üretilir
            logits = torch.tensor([[-10.0, -10.0, -10.0, 10.0, -10.0, -10.0, -10.0, -10.0, -10.0]])
            return type("Out", (), {"logits": logits})()

    registry = ModelRegistry()
    registry.clear()
    vit_dir = tmp_path / "vit-age-classifier"
    vit_dir.mkdir()
    # Singleton önbelleğe sahte (processor, model) çifti yerleştirilir
    registry.get_or_load(f"age_vit:{vit_dir}", lambda: (_FakeProcessor(), _FakeModel()))

    config = PersonAgeConfig(vit_age_model_path=str(vit_dir))
    est = ViTAgeEstimator(config=config, registry=registry).estimate(
        np.zeros((64, 64, 3), dtype=np.uint8)
    )
    # Orta nokta 24.5 yuvarlanınca 24 veya 25, aralığı ise ±5 yıl olmalıdır
    assert 24 <= est.value <= 25
    assert est.range == f"{est.value - 5}-{est.value + 5}"
    registry.clear()
