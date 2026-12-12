"""Kişi tespiti ve yaş tahmini için yapılandırma ayarları."""

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_EXTERNAL_MODELS_DIR = Path.home() / ".cache" / "k3_person_age_models"


def resolve_model_weight_path(filename: str, configured_path: str | None = None) -> Path:
    """Özel yol, ortam değişkeni, repo dışı önbellek ve yerel `models/` sırasıyla ağırlık yolunu çözer."""
    if configured_path:
        return Path(configured_path)
    env_dir = os.getenv("PERSON_AGE_MODELS_DIR")
    candidates = [
        *([Path(env_dir) / filename] if env_dir else []),
        DEFAULT_EXTERNAL_MODELS_DIR / filename,
        Path("models") / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return Path("models") / filename


@dataclass(frozen=True)
class PersonAgeConfig:
    """Modül eşiklerini ve model parametrelerini tutan değişmez ayar sınıfı."""

    # Düşük güvenli yanlış kişi tespitlerini elemek için varsayılan alt sınır
    person_confidence_threshold: float = 0.50

    # Yüz tespiti ve yüz–kişi eşleştirme eşikleri
    face_confidence_threshold: float = 0.50
    face_match_min_containment: float = 0.50
    face_match_ambiguity_margin: float = 0.10

    # Çıkarım yapılacak donanım hedefi ("cpu" veya "cuda")
    device: str = "cpu"

    # Hafif model ağırlık adları ve isteğe bağlı özel dosya yolları
    person_model_name: str = "yolov8n.pt"
    person_model_path: str | None = None
    face_model_name: str = "face_detection_yunet_2023mar.onnx"
    face_model_path: str | None = None
    age_model_name: str = "age_googlenet.onnx"
    age_model_path: str | None = None
    # Yerel ViT yaş sınıflandırıcı klasörü mevcutsa ONNX yerine öncelikli kullanılır
    vit_age_model_dir: str = "vit-age-classifier"
    vit_age_model_path: str | None = None

    # Kutu gürültüsü, minimum yüz kırpım boyutu ve çevre payı ayarları
    min_box_size_px: float = 2.0
    min_face_size_px: float = 20.0
    face_crop_margin: float = 0.15
    # Büyük görüntülerde CPU çıkarımını hızlandırmak için en uzun kenar sınırı (None = kapalı)
    max_inference_side: int | None = 1280

    def __post_init__(self) -> None:
        """Başlangıçta geçersiz eşik değerlerini erken yakalar."""
        # Tüm olasılık ve oran eşikleri [0.0, 1.0] aralığında kalmalıdır
        bounded_ratios = (
            ("person_confidence_threshold", self.person_confidence_threshold),
            ("face_confidence_threshold", self.face_confidence_threshold),
            ("face_match_min_containment", self.face_match_min_containment),
            ("face_match_ambiguity_margin", self.face_match_ambiguity_margin),
            ("face_crop_margin", self.face_crop_margin),
        )
        for name, value in bounded_ratios:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} 0.0 ile 1.0 arasında olmalıdır.")

        # Negatif piksel boyutu fiziksel olarak geçersizdir
        if self.min_box_size_px < 0.0 or self.min_face_size_px < 0.0:
            raise ValueError("min_box_size_px ve min_face_size_px negatif olamaz.")

        # Ölçekleme üst sınırı verilmişse pozitif tam sayı olmalıdır
        if self.max_inference_side is not None and self.max_inference_side <= 0:
            raise ValueError("max_inference_side pozitif olmalıdır.")
