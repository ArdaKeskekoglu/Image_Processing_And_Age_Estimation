"""Hata izolasyonu, görüntü dönüşümü, Singleton ve yapılandırma white-box testleri."""

import sys
from typing import Any

import numpy as np
import pytest
from PIL import Image

from backend.person_age.config import PersonAgeConfig
from backend.person_age.detectors.person_detector import YOLOv8PersonDetector
from backend.person_age.model_registry import ModelRegistry
from backend.person_age.schemas import ModuleStatus, PersonDetection
from backend.person_age.service import PersonAgeService


class _FailingPersonDetector:
    """Model çıkarım hatasını simüle eden test dedektörü."""

    def detect(self, image_rgb: np.ndarray) -> list[PersonDetection]:
        """Her çağrıda çalışma zamanı hatası fırlatır."""
        # Servisin istisnayı yakalayıp yakalamadığını ölçmek için hata üretir
        raise RuntimeError("Simüle edilmiş model ağırlık hatası")


class _ShapeRecordingDetector:
    """Servisten gelen görüntünün RGB boyutunu kaydeden test dedektörü."""

    def __init__(self) -> None:
        # En son gelen görüntünün şekli doğrulama için saklanır
        self.received_shape: Any = None

    def detect(self, image_rgb: np.ndarray) -> list[PersonDetection]:
        """Gelen dizinin şeklini saklar ve boş tespit listesi döner."""
        self.received_shape = image_rgb.shape
        return []


def test_service_isolates_detector_exceptions_without_crashing() -> None:
    """Dedektör hata verse bile servis çökmez ve person_count None döner."""
    # Geçerli bir görüntüyle bozuk model durumu test edilir
    dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
    service = PersonAgeService(person_detector=_FailingPersonDetector())

    result = service.analyze(dummy_image)

    # Hata durumunda person_count kesinlikle 0 değil None olmalıdır
    assert result.status == ModuleStatus.ERROR
    assert result.person_count is None
    assert result.persons == []
    assert len(result.warnings) == 1


@pytest.mark.parametrize(
    "bad_input",
    [
        # Boş nesne, boş dizi, 5 kanallı dizi ve hatalı metin girdileri
        None,
        np.array([], dtype=np.uint8),
        np.zeros((50, 50, 5), dtype=np.uint8),
        "gecersiz_yol.jpg",
    ],
)
def test_service_handles_invalid_inputs_gracefully(bad_input: Any) -> None:
    """Geçersiz veya bozuk görüntüler istisna fırlatmak yerine ERROR yanıtı üretir."""
    service = PersonAgeService(person_detector=_ShapeRecordingDetector())

    result = service.analyze(bad_input)

    # Hiçbir bozuk girdi çökme oluşturmamalıdır
    assert result.status == ModuleStatus.ERROR
    assert result.person_count is None
    assert result.persons == []
    assert result.warnings


def test_service_normalizes_grayscale_and_rgba_images_to_rgb() -> None:
    """Gri seviye numpy ve RGBA PIL görselleri dedektöre 3 kanallı RGB olarak gider."""
    recorder = _ShapeRecordingDetector()
    service = PersonAgeService(person_detector=recorder)

    # 2 boyutlu gri görüntü 3 kanala genişletilmelidir
    gray_image = np.zeros((60, 80), dtype=np.uint8)
    gray_result = service.analyze(gray_image)
    assert gray_result.status == ModuleStatus.OK
    assert recorder.received_shape == (60, 80, 3)

    # 4 kanallı RGBA numpy dizisi 3 kanallı RGB'ye indirgenmelidir
    rgba_array = np.zeros((50, 70, 4), dtype=np.uint8)
    rgba_result = service.analyze(rgba_array)
    assert rgba_result.status == ModuleStatus.OK
    assert recorder.received_shape == (50, 70, 3)

    # RGBA modundaki PIL görüntüsü de 3 kanallı RGB'ye çevrilmelidir
    rgba_pil = Image.new("RGBA", (90, 70), color=(255, 0, 0, 128))
    pil_result = service.analyze(rgba_pil)
    assert pil_result.status == ModuleStatus.OK
    assert recorder.received_shape == (70, 90, 3)


def test_yolo_detector_missing_dependency_is_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """ultralytics kurulu değilken servis çökmeden kontrollü hata mesajı döner."""
    registry = ModelRegistry()
    registry.clear()
    # Paket yokluğunu kesin simüle etmek için modül önbelleği geçici kapatılır
    monkeypatch.setitem(sys.modules, "ultralytics", None)

    detector = YOLOv8PersonDetector(registry=registry)
    service = PersonAgeService(person_detector=detector)
    result = service.analyze(np.zeros((100, 100, 3), dtype=np.uint8))

    # Eksik paket mesajı kullanıcıya kontrollü biçimde dönmelidir
    assert result.status == ModuleStatus.ERROR
    assert result.person_count is None
    assert "ultralytics" in result.warnings[0]


def test_model_registry_singleton_loads_model_only_once() -> None:
    """ModelRegistry aynı örneği paylaşır ve yükleyici fonksiyonu tek kez çağırır."""
    reg_a = ModelRegistry()
    reg_b = ModelRegistry()
    # İki farklı çağrı aynı bellek örneğini vermelidir
    assert reg_a is reg_b

    reg_a.clear()
    load_calls = 0

    def _fake_loader() -> str:
        nonlocal load_calls
        # Yükleme sayacı yalnızca ilk çağrıda artmalıdır
        load_calls += 1
        return "mock-model-instance"

    first = reg_a.get_or_load("yolo:test", _fake_loader)
    second = reg_b.get_or_load("yolo:test", _fake_loader)

    # Önbellek isabetinde yükleyici tekrar çağrılmamalıdır
    assert first == second == "mock-model-instance"
    assert load_calls == 1
    assert reg_b.has_model("yolo:test") is True

    # Boş model anahtarı kabul edilmemelidir
    with pytest.raises(ValueError):
        reg_a.get_or_load("   ", _fake_loader)

    reg_a.clear()


def test_config_validates_threshold_and_box_size_bounds() -> None:
    """Geçersiz eşik veya negatif kutu boyutu yapılandırma aşamasında reddedilir."""
    # Kişi, yüz ve eşleştirme eşikleri [0, 1] dışında reddedilmelidir
    with pytest.raises(ValueError):
        PersonAgeConfig(person_confidence_threshold=1.5)

    with pytest.raises(ValueError):
        PersonAgeConfig(face_confidence_threshold=-0.1)

    with pytest.raises(ValueError):
        PersonAgeConfig(face_match_min_containment=1.2)

    # Negatif minimum kutu boyutu da geçersizdir
    with pytest.raises(ValueError):
        PersonAgeConfig(min_box_size_px=-1.0)
