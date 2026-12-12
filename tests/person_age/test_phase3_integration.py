"""Yüksek çözünürlük ters kutu dönüşümü ve gerçek GIF ilk kare entegrasyon testleri (Adım 3B)."""

import importlib.util
import os
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from backend.person_age.config import PersonAgeConfig
from backend.person_age.model_registry import ModelRegistry
from backend.person_age.schemas import AgeEstimate, AgeStatus, ModuleStatus
from backend.person_age.service import PersonAgeService

# Testler yalnızca gerçek paketler ve yerel/önbellek ağırlıklar mevcutsa çalışır
_ULTRALYTICS_SPEC = importlib.util.find_spec("ultralytics")
_ORT_SPEC = importlib.util.find_spec("onnxruntime")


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


def _require_phase3_config(max_side: int = 1280) -> tuple[PersonAgeConfig, Path]:
    """Yerel/önbellek ağırlıklar yoksa testi ağ indirmesi yapmadan atlar."""
    # Çevrimdışı ortamlarda beklenmeyen indirme tetiklenmemelidir
    if _ULTRALYTICS_SPEC is None or _ULTRALYTICS_SPEC.origin is None or _ORT_SPEC is None:
        pytest.skip("ultralytics veya onnxruntime kurulu değil.")
    yolo_w = _resolve_weight("yolov8n.pt")
    yunet_w = _resolve_weight("face_detection_yunet_2023mar.onnx")
    age_w = _resolve_weight("age_googlenet.onnx")
    for weight in (yolo_w, yunet_w, age_w):
        if not weight.exists():
            pytest.skip(f"Yerel ağırlık bulunamadı: {weight}")
    # Yerel YOLO, YuNet ve age_googlenet yollarıyla yapılandırma döner
    return (
        PersonAgeConfig(
            person_model_path=str(yolo_w),
            face_model_path=str(yunet_w),
            age_model_path=str(age_w),
            max_inference_side=max_side,
        ),
        Path(_ULTRALYTICS_SPEC.origin).parent / "assets",
    )


def test_real_pipeline_scales_high_res_boxes_back_to_original_space() -> None:
    """2x yüksek çözünürlüklü görselde kutular orijinal 2560px uzayına geri döner."""
    config, assets_dir = _require_phase3_config(max_side=1280)
    asset_path = assets_dir / "zidane.jpg"
    # Paket içindeki örnek görsel yoksa test atlanır
    if not asset_path.exists():
        pytest.skip(f"Örnek görsel bulunamadı: {asset_path}")

    # Temiz başlangıç için model önbelleği sıfırlanır
    ModelRegistry().clear()
    # 1280x720 görsel 2560x1440 boyutuna çıkarılarak ölçekleme + ters dönüşüm sınanır
    with Image.open(asset_path) as img:
        high_res = img.convert("RGB").resize((img.width * 2, img.height * 2))
        orig_w, orig_h = high_res.size
        result = PersonAgeService(config=config).analyze(high_res)

    # Çıktı durumu ve kişi sayısı doğrulanır
    assert result.status == ModuleStatus.OK
    assert result.person_count == 2
    # Sağdaki kişinin kutusu 1280px sınırını aşıp orijinal 2560px uzayında olmalıdır
    assert max(p.bbox[2] for p in result.persons) > 1280.0
    for person in result.persons:
        x1, y1, x2, y2 = person.bbox
        # Tüm kutuların orijinal görüntü sınırlarında kaldığı ve yaş aldığı kontrol edilir
        assert 0.0 <= x1 < x2 <= float(orig_w)
        assert 0.0 <= y1 < y2 <= float(orig_h)
        assert person.age_status == AgeStatus.OK
        assert isinstance(person.age_estimate, AgeEstimate)


def test_real_pipeline_analyzes_first_frame_of_animated_gif() -> None:
    """Gerçek 2 kareli GIF'te ilk karedeki kişiler ve yaşları analiz edilir."""
    config, assets_dir = _require_phase3_config(max_side=1280)
    asset_path = assets_dir / "zidane.jpg"
    # Paket içindeki örnek görsel mevcut olmalıdır
    if not asset_path.exists():
        pytest.skip(f"Örnek görsel bulunamadı: {asset_path}")

    # Kare 1: iki kişili gerçek görüntü; Kare 2: boş siyah kare
    with Image.open(asset_path) as base_img:
        frame_1 = base_img.convert("RGB")
        frame_2 = Image.new("RGB", frame_1.size, color=(0, 0, 0))
        gif_buffer = BytesIO()
        # Bellekte animasyonlu iki kareli GIF akışı oluşturulur
        frame_1.save(
            gif_buffer,
            format="GIF",
            save_all=True,
            append_images=[frame_2],
            duration=100,
        )
        gif_buffer.seek(0)

        # Singleton önbellek sıfırlanarak GIF analizi çalıştırılır
        ModelRegistry().clear()
        with Image.open(gif_buffer) as animated_gif:
            result = PersonAgeService(config=config).analyze(animated_gif)

    # İlk karedeki 2 kişi tespit edilip GIF uyarısı eklenmelidir
    assert result.status == ModuleStatus.OK
    assert result.person_count == 2
    assert any("GIF" in w for w in result.warnings)
    # Her iki kişi için de yaş tahmininin üretildiği doğrulanır
    assert all(p.age_status == AgeStatus.OK for p in result.persons)
