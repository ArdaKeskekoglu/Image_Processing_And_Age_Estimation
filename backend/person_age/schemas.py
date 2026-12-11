"""Ortak API sözleşmesiyle uyumlu K3 veri şemaları (US-05 ve US-06)."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class ModuleStatus(str, Enum):
    """Ortak API sözleşmesindeki modül durum kodları."""

    # Başarılı, belirsiz, kullanılamaz ve hatalı modül durumları
    OK = "ok"
    UNCERTAIN = "uncertain"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class AgeStatus(str, Enum):
    """Kişi bazlı yaş tahmini durum kodları."""

    # Yüz görünmüyorsa UNAVAILABLE, tahmin belirsizse UNCERTAIN döner
    OK = "ok"
    UNCERTAIN = "uncertain"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


# Kutu tipi: orijinal görüntü piksel uzayında [x1, y1, x2, y2]
BoundingBox = tuple[float, float, float, float]


def _validate_bbox_order(bbox: BoundingBox) -> BoundingBox:
    """Kutu koordinatlarının x2 > x1 ve y2 > y1 kuralına uyduğunu doğrular."""
    x1, y1, x2, y2 = bbox
    # Ters veya sıfır alanlı kutuların alt katmanlara geçmesini engeller
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox koordinatları x2 > x1 ve y2 > y1 koşulunu sağlamalıdır.")
    return bbox


class PersonDetection(BaseModel):
    """Ham kişi dedektörü çıktısını temsil eden ara veri modeli."""

    # Orijinal piksel uzayında kutu ve [0, 1] aralığında güven skoru
    bbox: BoundingBox
    detection_score: float = Field(ge=0.0, le=1.0)

    @field_validator("bbox")
    @classmethod
    def check_bbox(cls, value: BoundingBox) -> BoundingBox:
        """Koordinat sıralamasını doğrular."""
        # Ortak doğrulama yardımcısı ile kod tekrarı önlenir
        return _validate_bbox_order(value)


class FaceDetection(BaseModel):
    """Yüz dedektörü çıktısı için ara veri modeli."""

    # Yüz kutusu koordinatı ve yüz dedektörü güven skoru
    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("bbox")
    @classmethod
    def check_bbox(cls, value: BoundingBox) -> BoundingBox:
        """Koordinat sıralamasını doğrular."""
        # Kişi kutusuyla aynı geometrik kural uygulanır
        return _validate_bbox_order(value)


class AgeEstimate(BaseModel):
    """Yaş tahminini yaklaşık sayı ve belirsizlik aralığıyla sunar."""

    # Kesin yaş iddiası yerine yaklaşık nokta tahmin ve ±aralık gösterilir
    value: int = Field(ge=0, le=110)
    range: str


class PersonAgeItem(BaseModel):
    """API sözleşmesindeki `persons[]` öğe şeması."""

    # Geçici görüntü içi sıra numarası (kimlik tespiti değildir)
    id: int = Field(ge=1)
    # Orijinal görüntü piksel koordinatları: [x1, y1, x2, y2]
    bbox: list[float] = Field(min_length=4, max_length=4)
    detection_score: float = Field(ge=0.0, le=1.0)
    # Yüz yoksa, belirsizse veya yaş aşaması devre dışıysa null kalır
    age_estimate: AgeEstimate | Any | None = None
    age_status: AgeStatus = AgeStatus.UNAVAILABLE
    # Eşleşen yüz kutusu varsa orijinal piksel koordinatlarıyla saklanır
    face_bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)


class PersonAgeResult(BaseModel):
    """PersonAgeService tarafından döndürülen standart modül çıktısı."""

    # Modül genel durumu ve bulunan kişi listesi
    status: ModuleStatus
    persons: list[PersonAgeItem] = Field(default_factory=list)
    # Başarılı sayımda int (0 dahil); modül hatasında None (sıfır anlamına gelmez)
    person_count: int | None = Field(default=None, ge=0)
    # Kullanıcıya gösterilecek açıklayıcı uyarılar listesi
    warnings: list[str] = Field(default_factory=list)
