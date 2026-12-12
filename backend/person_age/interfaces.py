"""Strategy tasarım kalıbı için K3 soyut model arayüzleri."""

from typing import Any, Protocol, runtime_checkable

import numpy as np

from backend.person_age.schemas import FaceDetection, PersonDetection


@runtime_checkable
class PersonDetector(Protocol):
    """Kişi tespiti yapan tüm dedektör stratejilerinin uyması gereken arayüz."""

    # Her strateji RGB görüntü alıp kişi kutusu listesi döndürmelidir
    def detect(self, image_rgb: np.ndarray) -> list[PersonDetection]:
        """RGB numpy görüntüsünde kişi kutularını ve güven skorlarını döndürür."""
        # Alt sınıflar veya yapısal eşleşen sınıflar burayı uygular
        ...


@runtime_checkable
class FaceDetector(Protocol):
    """Faz 2'de eklenecek yüz tespit stratejileri için sözleşme arayüzü."""

    # Yüz dedektörü değiştirildiğinde servis katmanı etkilenmez
    def detect(self, image_rgb: np.ndarray) -> list[FaceDetection]:
        """RGB numpy görüntüsünde yüz kutularını ve güven skorlarını döndürür."""
        # OpenCV YuNet veya alternatif yüz dedektörleri bu sözleşmeye uyar
        ...


@runtime_checkable
class AgeEstimator(Protocol):
    """Faz 2'de eklenecek yaş tahmin stratejileri için sözleşme arayüzü."""

    # Hafif ONNX modelinden ileride ViT modeline geçiş bu arayüzle sağlanır
    def estimate(self, face_crop_rgb: np.ndarray) -> Any:
        """Kırpılmış yüz görüntüsünden yaklaşık yaş veya yaş aralığı üretir."""
        # Yalnızca eşleşmiş ve görünür yüz kırpımları buraya gönderilir
        ...
