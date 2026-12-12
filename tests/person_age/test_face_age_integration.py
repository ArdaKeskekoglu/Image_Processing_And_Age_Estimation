"""Gerçek YOLOv8n + OpenCV YuNet + age_googlenet ONNX entegrasyon testleri (Adım 2B)."""

import importlib.util
from pathlib import Path

import pytest
from PIL import Image

from backend.person_age.config import PersonAgeConfig
from backend.person_age.model_registry import ModelRegistry
from backend.person_age.schemas import AgeEstimate, AgeStatus, ModuleStatus
from backend.person_age.service import PersonAgeService

# Testler yalnızca ultralytics, onnxruntime ve yerel ağırlıklar mevcutsa çalışır
_ULTRALYTICS_SPEC = importlib.util.find_spec("ultralytics")
_ORT_SPEC = importlib.util.find_spec("onnxruntime")

_YOLO_WEIGHT = Path("models/yolov8n.pt")
_YUNET_WEIGHT = Path("models/face_detection_yunet_2023mar.onnx")
_AGE_WEIGHT = Path("models/age_googlenet.onnx")


def _require_all_weights() -> tuple[PersonAgeConfig, Path]:
    """Tüm yerel model dosyaları yoksa testi ağ indirmesi yapmadan atlar."""
    # Çevrimdışı ortamlarda beklenmeyen ağ indirmesi engellenir
    if _ULTRALYTICS_SPEC is None or _ULTRALYTICS_SPEC.origin is None or _ORT_SPEC is None:
        pytest.skip("ultralytics veya onnxruntime kurulu değil.")
    for weight in (_YOLO_WEIGHT, _YUNET_WEIGHT, _AGE_WEIGHT):
        if not weight.exists():
            pytest.skip(f"Yerel ağırlık bulunamadı: {weight}")
    return (
        PersonAgeConfig(
            person_model_path=str(_YOLO_WEIGHT),
            face_model_path=str(_YUNET_WEIGHT),
            age_model_path=str(_AGE_WEIGHT),
        ),
        Path(_ULTRALYTICS_SPEC.origin).parent / "assets",
    )


def test_real_pipeline_matches_two_visible_adult_faces_t11() -> None:
    """İki görünür yetişkin yüzü kişi kutularıyla eşleşir ve yaş tahmini alır (T11)."""
    config, assets_dir = _require_all_weights()
    asset_path = assets_dir / "zidane.jpg"
    # Paket örnek görseli mevcut değilse test atlanır
    if not asset_path.exists():
        pytest.skip(f"Örnek görsel bulunamadı: {asset_path}")

    ModelRegistry().clear()
    # Gerçek üçlü model zinciri (YOLO + YuNet + age_googlenet) çalıştırılır
    with Image.open(asset_path) as img:
        result = PersonAgeService(config=config).analyze(img)

    # İki kişinin de sayıldığı ve yüzleriyle eşleşip yaş aldığı doğrulanır
    assert result.status == ModuleStatus.OK
    assert result.person_count == 2
    estimated = [p for p in result.persons if p.age_status == AgeStatus.OK]
    assert len(estimated) == 2
    for person in estimated:
        assert isinstance(person.age_estimate, AgeEstimate)
        assert person.age_estimate.value >= 18


def test_real_pipeline_leaves_hidden_face_person_null_t12() -> None:
    """Yüzü görünmeyen kişi sayılır ama yaş tahmini null kalır (T11 + T12)."""
    config, assets_dir = _require_all_weights()
    asset_path = assets_dir / "bus.jpg"
    if not asset_path.exists():
        pytest.skip(f"Örnek görsel bulunamadı: {asset_path}")

    ModelRegistry().clear()
    # Üç kişiden ikisinin yüzü görünür, birinin yüzü görünmez olduğu sahne
    with Image.open(asset_path) as img:
        result = PersonAgeService(config=config).analyze(img)

    # Toplam kişi sayısı 3; yüzü görünen 2 kişi yaş alır, 1 kişi null kalır
    assert result.status == ModuleStatus.OK
    assert result.person_count == 3
    with_age = [p for p in result.persons if p.age_status == AgeStatus.OK]
    without_age = [p for p in result.persons if p.age_status == AgeStatus.UNAVAILABLE]
    assert len(with_age) == 2
    assert len(without_age) == 1
    assert without_age[0].age_estimate is None
