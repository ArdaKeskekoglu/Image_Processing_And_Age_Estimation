"""Yüz tespit kutularını filtreleme ve OpenCV YuNet strateji sınıfı."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from backend.person_age.config import PersonAgeConfig
from backend.person_age.geometry import clip_box_to_image
from backend.person_age.model_registry import ModelRegistry
from backend.person_age.schemas import FaceDetection


def filter_and_clip_faces(
    detections: Iterable[FaceDetection],
    image_width: int,
    image_height: int,
    confidence_threshold: float,
    min_box_size_px: float = 8.0,
) -> list[FaceDetection]:
    """Düşük güvenli ve çok küçük yüz kutularını eler; sınırlar içine kırpar."""
    # Geçersiz görüntü boyutlarında işlem yapmadan erken çık
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Görüntü genişliği ve yüksekliği pozitif olmalıdır.")

    accepted: list[FaceDetection] = []
    for det in detections:
        # Güven skoru alt sınırın altındaysa yüz adayı elenir
        if det.confidence < confidence_threshold:
            continue

        # Koordinatlar orijinal görüntü piksel sınırlarına kırpılır
        clipped = clip_box_to_image(det.bbox, image_width, image_height)
        if clipped is None:
            continue

        # Aşırı küçük yüz kırpımları yaş tahmini için güvenilir değildir
        box_w = clipped[2] - clipped[0]
        box_h = clipped[3] - clipped[1]
        if box_w < min_box_size_px or box_h < min_box_size_px:
            continue

        accepted.append(FaceDetection(bbox=clipped, confidence=round(det.confidence, 4)))

    # Deterministik sıra için yüzler soldan sağa dizilir
    accepted.sort(key=lambda item: (item.bbox[0], item.bbox[1]))
    return accepted


class YuNetFaceDetector:
    """OpenCV `FaceDetectorYN` (YuNet) ile yüz tespiti yapan Strategy sınıfı."""

    def __init__(
        self,
        config: PersonAgeConfig | None = None,
        registry: ModelRegistry | None = None,
    ) -> None:
        """Yapılandırma ve merkezi Singleton önbelleği ile başlatır."""
        self._config = config or PersonAgeConfig()
        # Ağırlık dosyası Singleton kayıt defteriyle tek sefer yüklenir
        self._registry = registry or ModelRegistry()

    def resolve_weight_path(self) -> Path:
        """Yapılandırma veya yerel `models/` klasöründen YuNet ONNX yolunu döner."""
        # Özel yol verilmişse onu, yoksa varsayılan yerel klasörü kullan
        if self._config.face_model_path:
            return Path(self._config.face_model_path)
        return Path("models") / self._config.face_model_name

    def _load_detector(self) -> Any:
        """OpenCV YuNet dedektörünü tembel biçimde oluşturur."""
        # Eksik OpenCV veya ağırlık dosyası durumunda anlaşılır hata verilir
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("opencv-python kurulu değil; YuNet yüz tespiti yapılamıyor.") from exc

        # Model ağırlık dosyasının diskte varlığı kontrol edilir
        weight_path = self.resolve_weight_path()
        if not weight_path.exists():
            raise RuntimeError(f"YuNet yüz modeli dosyası bulunamadı: {weight_path}")

        # Başlangıç boyutu her görselde `setInputSize` ile güncellenecektir
        # Harici GPU arka uç yoklamasını önlemek için açıkça OpenCV CPU seçilir
        return cv2.FaceDetectorYN.create(
            model=str(weight_path),
            config="",
            input_size=(320, 320),
            score_threshold=self._config.face_confidence_threshold,
            nms_threshold=0.3,
            top_k=5000,
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU,
        )

    def detect(self, image_rgb: np.ndarray) -> list[FaceDetection]:
        """Verilen RGB görüntüdeki yüzleri tespit edip kutu listesi döndürür."""
        # Dedektör örneği anahtar üzerinden Singleton önbellekten alınır
        weight_path = self.resolve_weight_path()
        detector = self._registry.get_or_load(f"yunet:{weight_path}", self._load_detector)

        height, width = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        # OpenCV YuNet BGR kanal sırası ve (genişlik, yükseklik) girdi boyutu bekler
        image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
        detector.setInputSize((width, height))
        _, faces = detector.detect(image_bgr)

        # Yüz bulunamadığında None dönebildiği için boş liste ile korunur
        if faces is None or len(faces) == 0:
            return []

        detections: list[FaceDetection] = []
        for row in faces:
            # YuNet satır biçimi: [x, y, w, h, ..., score]
            x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            score = float(row[-1])
            # Sıfır veya negatif genişlik/yükseklik içeren satırlar atlanır
            if w <= 0.0 or h <= 0.0:
                continue
            # Sağ-alt köşe koordinatına dönüştürülüp güven skoru [0, 1] aralığına çekilir
            detections.append(
                FaceDetection(bbox=(x, y, x + w, y + h), confidence=min(1.0, max(0.0, score)))
            )
        return detections
