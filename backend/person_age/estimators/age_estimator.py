"""Yüz kırpma, yaş aralığı oluşturma ve hafif ONNX yaş tahmini stratejisi."""

from pathlib import Path
from typing import Any

import numpy as np

from backend.person_age.config import PersonAgeConfig
from backend.person_age.model_registry import ModelRegistry
from backend.person_age.schemas import AgeEstimate, BoundingBox

# ONNX Model Zoo `age_googlenet` (Adience) modelinin 8 yaş sınıfı ve orta noktaları
ADIENCE_AGE_BRACKETS: tuple[tuple[str, int], ...] = (
    ("0-2", 1),
    ("4-6", 5),
    ("8-13", 10),
    ("15-20", 18),
    ("25-32", 28),
    ("38-43", 40),
    ("48-53", 50),
    ("60+", 68),
)
# `nateraw/vit-age-classifier` modelinin 9 yaş sınıfı ve beklenen değer orta noktaları
VIT_AGE_BRACKETS: tuple[tuple[str, float], ...] = (
    ("0-2", 1.0),
    ("3-9", 6.0),
    ("10-19", 14.5),
    ("20-29", 24.5),
    ("30-39", 34.5),
    ("40-49", 44.5),
    ("50-59", 54.5),
    ("60-69", 64.5),
    ("70+", 78.0),
)
# Adience/ImageNet BGR kanal ortalamaları
_GOOGLENET_BGR_MEAN = np.array([104.0, 117.0, 123.0], dtype=np.float32)


def build_age_estimate(predicted_age: float, margin_years: int = 5) -> AgeEstimate:
    """Tahmini yaş değerini belirsizlik aralığıyla birlikte standart şemaya çevirir."""
    # Yaş negatif olamaz ve gerçekçi insan yaşı sınırında yuvarlanır
    rounded_age = max(0, min(110, round(predicted_age)))
    lower = max(0, rounded_age - margin_years)
    upper = min(110, rounded_age + margin_years)
    return AgeEstimate(value=rounded_age, range=f"{lower}-{upper}")


def crop_face_with_margin(
    image_rgb: np.ndarray,
    bbox: BoundingBox,
    margin_ratio: float = 0.15,
    min_size_px: float = 20.0,
) -> np.ndarray | None:
    """Yüz kutusunu çevre payı ekleyerek kırpar; aşırı küçük kırpımları reddeder."""
    img_h, img_w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    x1, y1, x2, y2 = bbox
    box_w = x2 - x1
    box_h = y2 - y1

    # Yüz çevresinden ek bağlam almak için pay eklenir ve görüntü sınırına kırpılır
    pad_x = box_w * margin_ratio
    pad_y = box_h * margin_ratio
    cx1 = max(0, int(np.floor(x1 - pad_x)))
    cy1 = max(0, int(np.floor(y1 - pad_y)))
    cx2 = min(img_w, int(np.ceil(x2 + pad_x)))
    cy2 = min(img_h, int(np.ceil(y2 + pad_y)))

    # Kırpılan yüz minimum piksel eşiğinin altındaysa belirsiz sayılır
    if (cx2 - cx1) < min_size_px or (cy2 - cy1) < min_size_px:
        return None

    return np.ascontiguousarray(image_rgb[cy1:cy2, cx1:cx2])


class OnnxAgeEstimator:
    """Hafif ONNX yaş modeliyle (onnxruntime) yaş tahmini yapan Strategy sınıfı."""

    def __init__(
        self,
        config: PersonAgeConfig | None = None,
        registry: ModelRegistry | None = None,
    ) -> None:
        """Yapılandırma ve merkezi Singleton önbelleği ile başlatır."""
        self._config = config or PersonAgeConfig()
        # Oturum nesnesi uygulama boyunca tek kez oluşturulur
        self._registry = registry or ModelRegistry()

    def resolve_weight_path(self) -> Path:
        """Yapılandırma veya yerel `models/` klasöründen ONNX yaş modeli yolunu döner."""
        # Özel dosya yolu tanımlıysa öncelik ona verilir
        if self._config.age_model_path:
            return Path(self._config.age_model_path)
        return Path("models") / self._config.age_model_name

    def _load_session(self) -> Any:
        """ONNX Runtime oturumunu tembel biçimde başlatır."""
        # Paket veya model ağırlığı yoksa kontrollü çalışma zamanı hatası üretilir
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime paketi kurulu değil; ONNX yaş tahmini yapılamıyor."
            ) from exc

        # Model ağırlık dosyasının diskte varlığı doğrulanır
        weight_path = self.resolve_weight_path()
        if not weight_path.exists():
            raise RuntimeError(f"ONNX yaş modeli dosyası bulunamadı: {weight_path}")

        # CPUExecutionProvider ile GPU gerektirmeden çıkarım yapılır
        return ort.InferenceSession(str(weight_path), providers=["CPUExecutionProvider"])

    def _preprocess_face(self, face_crop_rgb: np.ndarray, input_shape: list[Any]) -> np.ndarray:
        """Kırpılmış RGB yüzü BGR ortalama çıkarımı ve NCHW tensörüne çevirir."""
        import cv2

        # Model giriş boyutları dinamik değilse doğrudan okunur (age_googlenet: 224x224)
        target_h = int(input_shape[2]) if len(input_shape) >= 4 and isinstance(input_shape[2], int) else 224
        target_w = int(input_shape[3]) if len(input_shape) >= 4 and isinstance(input_shape[3], int) else 224

        # RGB'den BGR'ye çevir, yeniden boyutlandır ve kanal ortalamasını çıkar
        face_bgr = face_crop_rgb[:, :, ::-1]
        resized = cv2.resize(face_bgr, (target_w, target_h)).astype(np.float32)
        normalized = resized - _GOOGLENET_BGR_MEAN
        # (H, W, C) -> (1, C, H, W) float32 dönüşümü yapılır
        chw = np.transpose(normalized, (2, 0, 1))
        return np.expand_dims(chw, axis=0)

    def estimate(self, face_crop_rgb: np.ndarray) -> AgeEstimate:
        """Kırpılmış RGB yüz görüntüsünden yaklaşık yaş ve aralık üretir."""
        # ONNX oturumu Singleton önbellek üzerinden yeniden kullanılır
        weight_path = self.resolve_weight_path()
        session = self._registry.get_or_load(f"age_onnx:{weight_path}", self._load_session)

        # Girdi tensörü hazırlanıp model çıkarımı çalıştırılır
        input_meta = session.get_inputs()[0]
        tensor = self._preprocess_face(face_crop_rgb, list(input_meta.shape))
        outputs = session.run(None, {input_meta.name: tensor})

        # 8 sınıflı Adience çıktısında en yüksek olasılıklı yaş grubu seçilir
        raw = np.asarray(outputs[0]).reshape(-1)
        if raw.size == 0:
            raise RuntimeError("Yaş modeli boş çıktı döndürdü.")
        if raw.size == len(ADIENCE_AGE_BRACKETS):
            bracket_range, midpoint = ADIENCE_AGE_BRACKETS[int(np.argmax(raw))]
            return AgeEstimate(value=midpoint, range=bracket_range)

        # Tek skaler çıktı veren alternatif ONNX modelleri için ortak dönüştürücü kullanılır
        return build_age_estimate(float(raw[0]))


class ViTAgeEstimator:
    """Yerel ViT (`nateraw/vit-age-classifier`) modeliyle yaş tahmini yapan Strategy sınıfı."""

    def __init__(
        self,
        config: PersonAgeConfig | None = None,
        registry: ModelRegistry | None = None,
    ) -> None:
        """Yapılandırma ve merkezi Singleton önbelleği ile başlatır."""
        self._config = config or PersonAgeConfig()
        # Ağır ViT ağırlıkları uygulama boyunca yalnızca bir kez belleğe alınır
        self._registry = registry or ModelRegistry()

    def resolve_model_dir(self) -> Path:
        """Yapılandırma veya yerel `models/` klasöründen ViT model dizinini döner."""
        if self._config.vit_age_model_path:
            return Path(self._config.vit_age_model_path)
        return Path("models") / self._config.vit_age_model_dir

    def _load_bundle(self) -> tuple[Any, Any]:
        """Yerel ViT işlemcisi ve sınıflandırma modelini ağ erişimi olmadan yükler."""
        try:
            from transformers import ViTForImageClassification, ViTImageProcessor
        except ImportError as exc:
            raise RuntimeError(
                "transformers paketi kurulu değil; ViT yaş tahmini yapılamıyor."
            ) from exc

        # Model klasörünün diskte varlığı doğrulanır
        model_dir = self.resolve_model_dir()
        if not model_dir.exists():
            raise RuntimeError(f"ViT yaş modeli klasörü bulunamadı: {model_dir}")

        # Yalnızca yerel dosyalar okunarak işlem sırasında dış ağ isteği engellenir
        processor = ViTImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
        model = ViTForImageClassification.from_pretrained(str(model_dir), local_files_only=True)
        model.eval()
        return processor, model

    def estimate(self, face_crop_rgb: np.ndarray) -> AgeEstimate:
        """Kırpılmış RGB yüz görüntüsünden softmax beklenen değeriyle yaş ve aralık üretir."""
        import torch
        from PIL import Image

        # İşlemci ve model Singleton önbellek üzerinden yeniden kullanılır
        model_dir = self.resolve_model_dir()
        processor, model = self._registry.get_or_load(f"age_vit:{model_dir}", self._load_bundle)

        # NumPy dizisi uint8 RGB PIL görüntüsüne çevrilir
        uint8_rgb = np.clip(face_crop_rgb, 0, 255).astype(np.uint8, copy=False)
        pil_image = Image.fromarray(uint8_rgb, mode="RGB")
        inputs = processor(images=pil_image, return_tensors="pt")

        # Gradyan hesabı kapatılarak CPU çıkarımı hızlandırılır
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        # Sınıf olasılıkları orta noktalarla ağırlıklandırılarak sürekli tam yaş hesaplanır
        if probs.size != len(VIT_AGE_BRACKETS):
            raise RuntimeError(f"Beklenmeyen ViT yaş sınıf sayısı: {probs.size}")
        midpoints = np.array([item[1] for item in VIT_AGE_BRACKETS], dtype=np.float64)
        expected_age = float(np.sum(probs * midpoints))
        return build_age_estimate(expected_age, margin_years=3)
