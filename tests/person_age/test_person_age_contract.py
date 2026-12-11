"""Ortak API sözleşmesi (docs/10-api-sozlesmesi.md) JSON kontrat testleri."""

import json

import numpy as np

from backend.person_age.estimators.age_estimator import build_age_estimate
from backend.person_age.schemas import (
    AgeEstimate,
    FaceDetection,
    PersonDetection,
)
from backend.person_age.service import PersonAgeService

# Ortak API sözleşmesinde izin verilen durum değerleri
_ALLOWED_STATUSES = {"ok", "uncertain", "unavailable", "error"}


class _ContractPersonStub:
    """Kontrat testi için sabit kişi tespiti üreten dedektör."""

    def __init__(self, detections: list[PersonDetection], fail: bool = False) -> None:
        # Sabit tespit listesi ve isteğe bağlı hata bayrağı saklanır
        self._detections = detections
        self._fail = fail

    def detect(self, image_rgb: np.ndarray) -> list[PersonDetection]:
        """Hata bayrağına göre tespit listesi döner veya hata üretir."""
        # Hata senaryosunda kontratın person_count=null döndürdüğü ölçülür
        if self._fail:
            raise RuntimeError("Kontrat hata testi")
        return self._detections


class _ContractFaceStub:
    """Kontrat testi için sabit yüz tespiti üreten dedektör."""

    def __init__(self, faces: list[FaceDetection]) -> None:
        # Eşleştirme için kontrollü yüz listesi tutulur
        self._faces = faces

    def detect(self, image_rgb: np.ndarray) -> list[FaceDetection]:
        """Sabit yüz listesini döndürür."""
        return self._faces


class _ContractAgeStub:
    """Kontrat testi için standart yaş tahmini üreten tahminci."""

    def estimate(self, face_crop_rgb: np.ndarray) -> AgeEstimate:
        """Yaklaşık yaş ve aralık içeren standart nesne döndürür."""
        # Ortak sözleşme için `value` ve `range` alanlarını üretir
        return build_age_estimate(28)


def test_api_contract_success_payload_matches_shared_schema() -> None:
    """Başarılı analiz JSON çıktısı ortak API sözleşmesi alanlarıyla birebir uyuşur."""
    service = PersonAgeService(
        person_detector=_ContractPersonStub(
            [PersonDetection(bbox=(20.0, 20.0, 120.0, 260.0), detection_score=0.92)]
        ),
        face_detector=_ContractFaceStub(
            [FaceDetection(bbox=(45.0, 35.0, 95.0, 95.0), confidence=0.95)]
        ),
        age_estimator=_ContractAgeStub(),
    )

    # JSON serileştirme turu (FastAPI yanıt üretimiyle özdeş)
    payload = json.loads(json.dumps(service.analyze(np.zeros((300, 300, 3), dtype=np.uint8)).model_dump(mode="json")))

    # Üst düzey zorunlu alanlar ve değer tipleri doğrulanır
    assert set(payload.keys()) == {"status", "persons", "person_count", "warnings"}
    assert payload["status"] in _ALLOWED_STATUSES
    assert payload["person_count"] == 1
    assert isinstance(payload["warnings"], list)

    # `persons[]` öğesinin sözleşme alanları ve aralıkları doğrulanır
    person = payload["persons"][0]
    assert set(person.keys()) == {
        "id",
        "bbox",
        "detection_score",
        "age_estimate",
        "age_status",
        "face_bbox",
    }
    assert person["id"] == 1
    assert len(person["bbox"]) == 4
    assert 0.0 <= person["detection_score"] <= 1.0
    assert person["age_status"] == "ok"
    assert person["age_estimate"] == {"value": 28, "range": "23-33"}
    assert person["face_bbox"] == [45.0, 35.0, 95.0, 95.0]


def test_api_contract_distinguishes_zero_persons_from_error_null() -> None:
    """Sıfır kişi (0) ile modül hatası (null) JSON çıktısında kesin biçimde ayrılır."""
    # Senaryo 1: Geçerli boş sahne -> person_count == 0
    zero_service = PersonAgeService(
        person_detector=_ContractPersonStub([]),
        face_detector=_ContractFaceStub([]),
        age_estimator=_ContractAgeStub(),
    )
    zero_payload = zero_service.analyze(np.zeros((100, 100, 3), dtype=np.uint8)).model_dump(mode="json")
    assert zero_payload["status"] == "ok"
    assert zero_payload["person_count"] == 0
    assert zero_payload["persons"] == []

    # Senaryo 2: Dedektör hatası -> person_count is None (null)
    err_service = PersonAgeService(
        person_detector=_ContractPersonStub([], fail=True),
        face_detector=_ContractFaceStub([]),
        age_estimator=_ContractAgeStub(),
    )
    err_payload = err_service.analyze(np.zeros((100, 100, 3), dtype=np.uint8)).model_dump(mode="json")
    assert err_payload["status"] == "error"
    assert err_payload["person_count"] is None
    assert err_payload["persons"] == []
    assert len(err_payload["warnings"]) >= 1
