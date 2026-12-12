"""Kişi tespit kutularını filtreleme, kırpma ve YOLOv8 strateji sınıfı."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from backend.person_age.config import PersonAgeConfig
from backend.person_age.geometry import clip_box_to_image
from backend.person_age.model_registry import ModelRegistry
from backend.person_age.schemas import PersonDetection

# COCO veri setinde 'person' sınıfının standart indeks numarası
COCO_PERSON_CLASS_ID = 0


def filter_and_clip_detections(
    detections: Iterable[PersonDetection],
    image_width: int,
    image_height: int,
    confidence_threshold: float,
    min_box_size_px: float = 2.0,
) -> list[PersonDetection]:
    """Düşük güvenli ve aşırı küçük kutuları eler; kalanları sıralı döndürür."""
    # Geçersiz görüntü boyutlarında işlem yapmadan erken çık
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Görüntü genişliği ve yüksekliği pozitif olmalıdır.")

    accepted: list[PersonDetection] = []
    for det in detections:
        # Güven skoru eşik değerin altındaysa yanlış pozitif riskine karşı ele
        if det.detection_score < confidence_threshold:
            continue

        # Koordinatları orijinal görüntü piksel sınırlarına kırp
        clipped = clip_box_to_image(det.bbox, image_width, image_height)
        if clipped is None:
            continue

        # Çok küçük gürültü kutularını genişlik ve yükseklik üzerinden ele
        box_w = clipped[2] - clipped[0]
        box_h = clipped[3] - clipped[1]
        if box_w < min_box_size_px or box_h < min_box_size_px:
            continue

        # Geçerli tespit yuvarlanmış skorla sonuç listesine eklenir
        accepted.append(
            PersonDetection(bbox=clipped, detection_score=round(det.detection_score, 4))
        )

    # Kişi numaralarının (id=1,2,3...) tutarlı olması için soldan sağa sırala
    accepted.sort(key=lambda item: (item.bbox[0], item.bbox[1]))
    return accepted


class YOLOv8PersonDetector:
    """Ultralytics YOLOv8n kullanarak kişi tespiti yapan Strategy sınıfı."""

    def __init__(
        self,
        config: PersonAgeConfig | None = None,
        registry: ModelRegistry | None = None,
    ) -> None:
        """Yapılandırma ve merkezi Singleton model önbelleği ile başlatır."""
        self._config = config or PersonAgeConfig()
        # Modeli her istekte yeniden yüklememek için Singleton kayıt defteri kullanılır
        self._registry = registry or ModelRegistry()

    def _resolve_weight_source(self) -> str:
        """Özel yol yoksa yerel `models/` klasöründeki ağırlığı önceliklendirir."""
        if self._config.person_model_path:
            return self._config.person_model_path
        # Yerel models/ klasörü varsa internet gerektirmeden oradan yüklenir
        local_weight = Path("models") / self._config.person_model_name
        if local_weight.exists():
            return str(local_weight)
        return self._config.person_model_name

    def _load_model(self) -> Any:
        """Ultralytics YOLO ağırlığını tembel (lazy) biçimde yükler."""
        # Ultralytics içe aktarılırken PIL.Image.open fonksiyonunu yamalamasını geri alıyoruz;
        # aksi halde bozuk görsellerde UnidentifiedImageError yerine pi_heif hatası fırlar
        from PIL import Image

        original_image_open = Image.open
        # Paket yalnızca gerçek çıkarım gerektiğinde içe aktarılır (Faz 1A izolasyonu)
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            # Eksik bağımlılık üst serviste yakalanıp kontrollü mesaja çevrilir
            raise RuntimeError(
                "ultralytics paketi kurulu değil; gerçek YOLOv8 çıkarımı yapılamıyor."
            ) from exc
        finally:
            Image.open = original_image_open

        # Belirlenen yerel ağırlık veya model adıyla YOLO örneği oluşturulur
        model = YOLO(self._resolve_weight_source())
        # YOLO(...) yüklemesi sırasında tekrar yama yapıldıysa orijinal Pillow korunur
        Image.open = original_image_open
        return model

    def detect(self, image_rgb: np.ndarray) -> list[PersonDetection]:
        """Verilen RGB görüntüdeki insanları tespit edip ham kutuları döndürür."""
        # Modeli anahtar bazlı Singleton önbellekten al veya ilk kez yükle
        weight_source = self._resolve_weight_source()
        model = self._registry.get_or_load(f"yolo:{weight_source}", self._load_model)

        # Ultralytics NumPy dizilerini BGR beklediği için kanal sırası çevrilir
        image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])

        # Yalnızca COCO 'person' sınıfını (id=0) eşik değerle iste
        results = model.predict(
            source=image_bgr,
            classes=[COCO_PERSON_CLASS_ID],
            conf=self._config.person_confidence_threshold,
            device=self._config.device,
            verbose=False,
        )

        # Boş tahmin sonucunda güvenli biçimde boş liste döndür
        if not results or results[0].boxes is None:
            return []

        # YOLO tensör çıktıları CPU listelerine dönüştürülür
        boxes = results[0].boxes
        coords = boxes.xyxy.cpu().tolist()
        scores = boxes.conf.cpu().tolist()

        # Her ham kutuyu ortak şema nesnesine dönüştür
        detections: list[PersonDetection] = []
        for xyxy, score in zip(coords, scores):
            detections.append(
                PersonDetection(
                    bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                    detection_score=float(score),
                )
            )
        return detections
