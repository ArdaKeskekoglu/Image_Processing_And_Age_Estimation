"""K3 resmi STD test senaryoları (T10, T11, T12) gerçek model doğrulamaları."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.person_age.config import PersonAgeConfig
from backend.person_age.model_registry import ModelRegistry
from backend.person_age.schemas import AgeEstimate, AgeStatus, ModuleStatus
from backend.person_age.service import PersonAgeService

# STD entegrasyon senaryoları yalnızca kurulu modeller mevcutsa çalıştırılır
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


def _std_service() -> tuple[PersonAgeService, Path]:
    """Yerel/önbellek K3 ağırlıklarıyla gerçek servis örneği döndürür."""
    # Eksik ağırlık varsa ağ indirmesi yapmadan testi atlar
    if _ULTRALYTICS_SPEC is None or _ULTRALYTICS_SPEC.origin is None or _ORT_SPEC is None:
        pytest.skip("ultralytics veya onnxruntime kurulu değil.")
    yolo_w = _resolve_weight("yolov8n.pt")
    yunet_w = _resolve_weight("face_detection_yunet_2023mar.onnx")
    age_w = _resolve_weight("age_googlenet.onnx")
    for weight in (yolo_w, yunet_w, age_w):
        if not weight.exists():
            pytest.skip(f"STD testi için yerel ağırlık bulunamadı: {weight}")
    # Temiz test başlangıcı için Singleton önbelleği sıfırlanır
    ModelRegistry().clear()
    # Üç yerel ağırlık yoluyla tam K3 servisi oluşturulur
    return (
        PersonAgeService(
            config=PersonAgeConfig(
                person_model_path=str(yolo_w),
                face_model_path=str(yunet_w),
                age_model_path=str(age_w),
            )
        ),
        Path(_ULTRALYTICS_SPEC.origin).parent / "assets",
    )


def test_std_t10_counts_zero_one_and_three_persons() -> None:
    """T10 / US-05: 0, 1 ve 3 kişili kontrollü örneklerde doğru kişi sayımı yapılır."""
    service, assets = _std_service()
    zidane_path = assets / "zidane.jpg"
    bus_path = assets / "bus.jpg"
    # Paket örnek görselleri eksikse test atlanır
    if not zidane_path.exists() or not bus_path.exists():
        pytest.skip("Paket örnek görselleri bulunamadı.")

    # 1) 0 kişili örnek: boş gri görüntü -> 0 kişi
    zero_res = service.analyze(np.full((240, 320, 3), 180, dtype=np.uint8))
    # Sıfır kişi çıktısı OK durumunda 0 dönmelidir
    assert zero_res.status == ModuleStatus.OK
    assert zero_res.person_count == 0

    # 2) 1 kişili örnek: `zidane.jpg` sağ yarı kırpımı -> 1 kişi
    with Image.open(zidane_path) as z_img:
        # Sağ yarı kırpılarak tek kişilik sahne oluşturulur
        one_person_crop = z_img.crop((740, 0, z_img.width, z_img.height))
        one_res = service.analyze(one_person_crop)
    # Tek kişilik kırpımda sayım kesin olarak 1 dönmelidir
    assert one_res.status == ModuleStatus.OK
    assert one_res.person_count == 1

    # 3) 3 kişili örnek: `bus.jpg` -> 3 kişi
    with Image.open(bus_path) as b_img:
        # Üç kişili sokak sahnesi doğrudan analiz edilir
        three_res = service.analyze(b_img)
    # Üç kişili sahnede sayım kesin olarak 3 dönmelidir
    assert three_res.status == ModuleStatus.OK
    assert three_res.person_count == 3


def test_std_t11_two_visible_adult_faces_matched_with_ages() -> None:
    """T11 / US-06: İki görünür yetişkin yüzü kişi kutularıyla eşleşir ve yaş tahmini alır."""
    service, assets = _std_service()
    zidane_path = assets / "zidane.jpg"
    # Örnek görsel mevcut olmalıdır
    if not zidane_path.exists():
        pytest.skip("zidane.jpg bulunamadı.")

    # Her iki kişi için de yüz kutusu ve yaş aralığı üretilmelidir
    with Image.open(zidane_path) as img:
        res = service.analyze(img)

    # İki kişi de sayılmalı ve geçerli yaş nesnesi almalıdır
    assert res.status == ModuleStatus.OK
    assert res.person_count == 2
    for person in res.persons:
        # Yüz kutusu ve yaş tahmini dolu dönmelidir
        assert person.age_status == AgeStatus.OK
        assert isinstance(person.age_estimate, AgeEstimate)
        assert person.face_bbox is not None


def test_std_t12_hidden_face_person_counted_with_null_age() -> None:
    """T12 / US-06: Yüzü görünmeyen kişi sayılır; yaş tahmini null kalır."""
    service, assets = _std_service()
    bus_path = assets / "bus.jpg"
    # Örnek görsel mevcut olmalıdır
    if not bus_path.exists():
        pytest.skip("bus.jpg bulunamadı.")

    # `bus.jpg` içindeki 3 kişiden yüzü görünmeyen 1 kişi null kalmalıdır
    with Image.open(bus_path) as img:
        res = service.analyze(img)

    # Yüzsüz kişi sayım içinde yer almalı ancak yaş ve yüz kutusu None kalmalıdır
    assert res.status == ModuleStatus.OK
    assert res.person_count == 3
    no_face_items = [p for p in res.persons if p.age_status == AgeStatus.UNAVAILABLE]
    assert len(no_face_items) == 1
    assert no_face_items[0].age_estimate is None
    assert no_face_items[0].face_bbox is None
