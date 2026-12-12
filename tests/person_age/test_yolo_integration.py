"""Gerçek YOLOv8n modeliyle 0, 2 ve çok kişili sayım entegrasyon testleri (Adım 1B)."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.person_age.config import PersonAgeConfig
from backend.person_age.model_registry import ModelRegistry
from backend.person_age.schemas import AgeStatus, ModuleStatus
from backend.person_age.service import PersonAgeService

# Testler yalnızca ultralytics ve yerel/önbellek ağırlık dosyası mevcutsa çalıştırılır
_ULTRALYTICS_SPEC = importlib.util.find_spec("ultralytics")


def _resolve_weight(filename: str) -> Path:
    env_dir = os.getenv("PERSON_AGE_MODELS_DIR")
    candidates = [
        *( [Path(env_dir) / filename] if env_dir else [] ),
        Path.home() / ".cache" / "k3_person_age_models" / filename,
        Path("models") / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def _require_local_weight() -> tuple[Path, Path]:
    """Yerel/önbellek YOLOv8n ağırlığı ve paket örnekleri yoksa testi atlar."""
    # Çevrimdışı ortamlarda beklenmeyen ağ indirmesi tetiklenmemelidir
    if _ULTRALYTICS_SPEC is None or _ULTRALYTICS_SPEC.origin is None:
        pytest.skip("ultralytics kurulu değil; gerçek YOLO testi atlandı.")
    weight = _resolve_weight("yolov8n.pt")
    if not weight.exists():
        pytest.skip(f"yolov8n.pt bulunamadı ({weight}); gerçek YOLO testi atlandı.")
    return weight, Path(_ULTRALYTICS_SPEC.origin).parent / "assets"


def _assert_boxes_in_bounds(
    result_persons: list,
    width: int,
    height: int,
) -> None:
    """Tüm tespit kutularının orijinal görüntü piksel sınırlarında olduğunu doğrular."""
    for idx, person in enumerate(result_persons, start=1):
        x1, y1, x2, y2 = person.bbox
        # Geçici kişi sıra numarası ve koordinat sınırları kontrol edilir
        assert person.id == idx
        assert 0.0 <= x1 < x2 <= float(width)
        assert 0.0 <= y1 < y2 <= float(height)
        assert isinstance(person.age_status, AgeStatus)


def test_real_yolo_counts_zero_persons_on_blank_image() -> None:
    """Kişisiz düz görüntüde gerçek YOLOv8n modeli 0 kişi döndürür."""
    weight_path, _ = _require_local_weight()
    # Önceki testlerden kalan önbellek temizlenerek gerçek yükleme denenir
    ModelRegistry().clear()

    # Kişi içermeyen sade bir görsel üzerinde çıkarım yapılır
    blank = np.full((240, 320, 3), 180, dtype=np.uint8)
    service = PersonAgeService(
        config=PersonAgeConfig(person_model_path=str(weight_path)),
    )

    result = service.analyze(blank)

    # Kişisiz görselde hata değil 0 sayısı beklenir
    assert result.status == ModuleStatus.OK
    assert result.person_count == 0
    assert result.persons == []


@pytest.mark.parametrize(
    "asset_name,min_expected_count",
    [
        # Ultralytics paketindeki iki oyunculu örnek görüntü
        ("zidane.jpg", 2),
        # Ultralytics paketindeki çok kişili sokak/otobüs örneği
        ("bus.jpg", 3),
    ],
)
def test_real_yolo_counts_multiple_persons_on_sample_assets(
    asset_name: str,
    min_expected_count: int,
) -> None:
    """Gerçek YOLOv8n kontrollü örnek görüntülerde kişileri ve kutuları üretir."""
    weight_path, assets_dir = _require_local_weight()
    asset_path = assets_dir / asset_name
    # Paket varlığına bağlı örnek görsel eksikse test kontrollü biçimde atlanır
    if not asset_path.exists():
        pytest.skip(f"Paket örnek görseli bulunamadı: {asset_path}")

    # PIL üzerinden yüklenen görsel doğrudan servise verilir
    with Image.open(asset_path) as img:
        width, height = img.size
        # Yerel YOLOv8n ağırlığı ile servis çalıştırılır
        service = PersonAgeService(
            config=PersonAgeConfig(person_model_path=str(weight_path)),
        )
        result = service.analyze(img)

    # Sayım, kişi listesi uzunluğu ve orijinal piksel koordinatları doğrulanır
    assert result.status == ModuleStatus.OK
    assert result.person_count is not None
    assert result.person_count >= min_expected_count
    assert len(result.persons) == result.person_count
    _assert_boxes_in_bounds(result.persons, width, height)
