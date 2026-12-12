"""K1 ortak sözleşme adaptörü ve `create_person_age_analyzer` fabrikası testleri."""

from enum import StrEnum
from io import BytesIO
from types import SimpleNamespace
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from backend.person_age import create_person_age_analyzer
from backend.person_age.adapter import K1PersonAgeAnalyzer, _to_k1_person_age_output
from backend.person_age.estimators.age_estimator import build_age_estimate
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


class _ContractModuleStatus(StrEnum):
    """K1 `backend.schemas.analysis.ModuleStatus` karşılığı."""

    # Ortak API sözleşmesindeki dört standart durum değeri
    OK = "ok"
    UNCERTAIN = "uncertain"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class _ContractAgeEstimate(BaseModel):
    """K1 `backend.schemas.analysis.AgeEstimate` karşılığı."""

    # K1 arayüzünün beklediği sayısal tahmin ve yaş aralığı alanları
    estimated_age: float | None = None
    range_min: int | None = None
    range_max: int | None = None
    unit: Literal["years"] = "years"


class _ContractPersonResult(BaseModel):
    """K1 `backend.schemas.analysis.PersonResult` karşılığı."""

    # Kişi kutusu, yaş nesnesi ve isteğe bağlı yüz kutusu alanları
    id: int
    bbox: tuple[float, float, float, float]
    detection_score: float
    age_estimate: _ContractAgeEstimate | None = None
    age_status: _ContractModuleStatus
    face_bbox: tuple[float, float, float, float] | None = None


class _ContractPersonAgeOutput(BaseModel):
    """K1 `backend.schemas.interfaces.PersonAgeOutput` karşılığı."""

    # K1 orkestrasyonunun doğruladığı üst düzey K3 çıktı şeması
    status: _ContractModuleStatus
    persons: list[_ContractPersonResult] = Field(default_factory=list)
    person_count: int | None = None
    warnings: list[str] = Field(default_factory=list)


class _StubPersonDet:
    """Adaptör testi için sabit tek kişi döndüren dedektör."""

    def detect(self, image_rgb: np.ndarray) -> list[PersonDetection]:
        """Tek kişi kutusu döndürür."""
        # Bayt çözme testi için sabit bir kişi kutusu üretilir
        return [PersonDetection(bbox=(10.0, 10.0, 90.0, 180.0), detection_score=0.91)]


class _StubFaceDet:
    """Adaptör testi için sabit yüz döndüren dedektör."""

    def detect(self, image_rgb: np.ndarray) -> list[FaceDetection]:
        """Tek yüz kutusu döndürür."""
        # Kişi kutusunun üst bölümüne denk gelen yüz kutusu döndürülür
        return [FaceDetection(bbox=(30.0, 20.0, 70.0, 70.0), confidence=0.95)]


class _StubAgeEst:
    """Adaptör testi için sabit yaş döndüren tahminci."""

    def estimate(self, face_crop_rgb: np.ndarray) -> AgeEstimate:
        """`28` yaş ve `23-33` aralığı döndürür."""
        # Tahmin adaptör dönüşümünü test etmek için sabit yaş üretilir
        return build_age_estimate(28)


def test_factory_creates_non_mock_k1_analyzer_and_handles_bytes() -> None:
    """Fabrika gerçek modül bayraklı adaptör üretir ve PNG/GIF/bozuk baytı izole eder."""
    # K1 ServiceRegistry bu fonksiyonu argümansız çağırarak gerçek modülü yükler
    analyzer = create_person_age_analyzer()
    assert isinstance(analyzer, K1PersonAgeAnalyzer)
    assert analyzer.is_mock is False

    # Bellekte 2 kareli (200x200) GIF bayt akışı oluşturularak bayt girişi sınanır
    gif_buf = BytesIO()
    f1 = Image.new("RGB", (200, 200), color=(255, 0, 0))
    f2 = Image.new("RGB", (200, 200), color=(0, 0, 255))
    # İki kareli GIF bayt dizisi belleğe yazılır
    f1.save(gif_buf, format="GIF", save_all=True, append_images=[f2], duration=100)

    # Sahte dedektörlerle adaptörün bayt çözme ve K3 servis bağlantısı doğrulanır
    stub_service = PersonAgeService(
        person_detector=_StubPersonDet(),
        face_detector=_StubFaceDet(),
        age_estimator=_StubAgeEst(),
    )
    stub_analyzer = K1PersonAgeAnalyzer(service=stub_service)
    # Geçerli GIF baytlarında analiz çökmeden çalışmalıdır
    ok_out = stub_analyzer.analyze(gif_buf.getvalue())
    # Kişi ve eşleşen yüz kutusu bozulmadan dönmelidir
    assert ok_out.person_count == 1
    assert tuple(ok_out.persons[0].face_bbox) == (30.0, 20.0, 70.0, 70.0)

    # Bozuk baytlarda adaptör istisna fırlatmak yerine ERROR sonucu döner
    err_out = stub_analyzer.analyze(b"not-a-valid-image-bytes")
    assert str(err_out.status.value) == "error"
    assert err_out.person_count is None


def test_k1_schema_mapping_produces_exact_contract_fields() -> None:
    """K3 çıktısı K1 `PersonAgeOutput` (`estimated_age`, `range_min/max`, `face_bbox`) biçimine dönüşür."""
    # K1 `backend.schemas.analysis` ve `backend.schemas.interfaces` modülleri simüle edilir
    fake_analysis = SimpleNamespace(
        ModuleStatus=_ContractModuleStatus,
        AgeEstimate=_ContractAgeEstimate,
        PersonResult=_ContractPersonResult,
    )
    fake_interfaces = SimpleNamespace(PersonAgeOutput=_ContractPersonAgeOutput)

    # Bir yaşlı ve bir yüzsüz kişiden oluşan örnek K3 sonucu hazırlanır
    k3_ok = PersonAgeResult(
        status=ModuleStatus.OK,
        persons=[
            PersonAgeItem(
                id=1,
                bbox=[10.0, 10.0, 100.0, 200.0],
                detection_score=0.92,
                age_estimate=AgeEstimate(value=28, range="25-32"),
                age_status=AgeStatus.OK,
                face_bbox=[35.0, 25.0, 75.0, 75.0],
            ),
            PersonAgeItem(
                id=2,
                bbox=[120.0, 10.0, 210.0, 200.0],
                detection_score=0.87,
                age_estimate=None,
                age_status=AgeStatus.UNAVAILABLE,
                face_bbox=None,
            ),
        ],
        person_count=2,
        warnings=["2 kişiden 1'i için görünür yüz tespit edilemedi."],
    )

    # K1 sözleşme nesnesine dönüşüm tüm alanlarıyla doğrulanır
    mapped = _to_k1_person_age_output(k3_ok, fake_analysis, fake_interfaces)
    assert mapped.status == _ContractModuleStatus.OK
    assert mapped.person_count == 2
    # K1 AgeEstimate alanları (estimated_age, range_min, range_max, unit) kontrol edilir
    assert mapped.persons[0].age_estimate.estimated_age == 28.0
    assert mapped.persons[0].age_estimate.range_min == 25
    assert mapped.persons[0].age_estimate.range_max == 32
    assert mapped.persons[0].age_estimate.unit == "years"
    assert mapped.persons[0].face_bbox == (35.0, 25.0, 75.0, 75.0)
    # Yüzsüz ikinci kişi null yaşla korunmalıdır
    assert mapped.persons[1].age_estimate is None
    assert mapped.persons[1].age_status == _ContractModuleStatus.UNAVAILABLE

    # Hata durumunda K1 kuralı person_count=None ve persons=[] gerektirir
    k3_err = PersonAgeResult(status=ModuleStatus.ERROR, persons=[], person_count=None, warnings=["err"])
    mapped_err = _to_k1_person_age_output(k3_err, fake_analysis, fake_interfaces)
    # Hata çıkışı boş kişi listesi ve None sayım döndürmelidir
    assert mapped_err.status == _ContractModuleStatus.ERROR
    assert mapped_err.person_count is None
    assert mapped_err.persons == []
