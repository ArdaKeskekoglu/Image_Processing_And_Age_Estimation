"""Kişi sayımı ve yaş tahmini iş akışını yöneten ana servis katmanı."""

import math
from typing import Any

import numpy as np
from PIL import Image

from backend.person_age.config import PersonAgeConfig
from backend.person_age.detectors.face_detector import (
    YuNetFaceDetector,
    filter_and_clip_faces,
)
from backend.person_age.detectors.person_detector import (
    YOLOv8PersonDetector,
    filter_and_clip_detections,
)
from backend.person_age.estimators.age_estimator import (
    OnnxAgeEstimator,
    ViTAgeEstimator,
    crop_face_with_margin,
)
from backend.person_age.geometry import compute_scaled_size, scale_box_to_original
from backend.person_age.interfaces import AgeEstimator, FaceDetector, PersonDetector
from backend.person_age.matcher import FaceMatchResult, match_faces_to_persons
from backend.person_age.schemas import (
    AgeStatus,
    FaceDetection,
    ModuleStatus,
    PersonAgeItem,
    PersonAgeResult,
    PersonDetection,
)

# Dışarıdan gelebilecek desteklenen ham görüntü tipleri
ImageInput = Image.Image | np.ndarray


def _to_rgb_array(image: ImageInput) -> tuple[np.ndarray, bool]:
    """PIL veya NumPy görüntüsünü doğrulanmış RGB dizisine çevirir; GIF bilgisini döner."""
    is_animated_gif = False
    # None veya desteklenmeyen tipler için erken TypeError üretilir
    if isinstance(image, Image.Image):
        # Çok kareli GIF görsellerinde politika gereği yalnızca ilk kare alınır
        is_animated_gif = bool(getattr(image, "is_animated", False))
        if is_animated_gif:
            image.seek(0)
        # GIF/RGBA/gri moddaki görseller tek kare RGB uzayına dönüştürülür
        rgb_image = image.convert("RGB")
        array = np.asarray(rgb_image)
    elif isinstance(image, np.ndarray):
        array = image
    else:
        raise TypeError("Desteklenmeyen görüntü tipi; PIL.Image veya np.ndarray bekleniyor.")

    # Boş veya 0 piksel boyutlu diziler geçersiz kabul edilir
    if array.size == 0 or array.ndim not in (2, 3):
        raise ValueError("Görüntü boyutları geçersiz (boş veya hatalı eksen sayısı).")

    # Gri seviye (H, W) diziyi 3 kanallı RGB biçimine genişlet
    if array.ndim == 2:
        # Tek kanal tüm RGB kanallarına kopyalanarak model girişiyle uyumlu hale gelir
        array = np.stack([array, array, array], axis=-1)

    # RGBA (4 kanal) verilmişse alfa kanalını at; diğer kanal sayıları reddedilir
    if array.shape[2] == 4:
        # Şeffaflık kanalı kişi tespiti için kullanılmaz
        array = array[:, :, :3]
    elif array.shape[2] != 3:
        raise ValueError(f"Beklenmeyen kanal sayısı: {array.shape[2]} (3 veya 4 beklenir).")

    # Doğrulanmış (H, W, 3) dizisi ve animasyonlu GIF bayrağı döndürülür
    return array, is_animated_gif


def _prepare_inference_image(
    image_rgb: np.ndarray,
    max_side: int | None,
) -> tuple[np.ndarray, float, float]:
    """Büyük görselleri oran koruyarak küçültür ve ters ölçek katsayılarını döner."""
    orig_h, orig_w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    scaled_w, scaled_h = compute_scaled_size(orig_w, orig_h, max_side)

    # Küçültme gerekmiyorsa kopyalama yapmadan 1.0 ölçeğiyle devam edilir
    if scaled_w == orig_w and scaled_h == orig_h:
        return image_rgb, 1.0, 1.0

    # PIL üzerinden yüksek kaliteli küçültme yapılır; orijinal görüntü korunur
    resized = Image.fromarray(image_rgb).resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)
    scale_x = orig_w / float(scaled_w)
    scale_y = orig_h / float(scaled_h)
    return np.asarray(resized), scale_x, scale_y


def _project_persons(
    detections: list[PersonDetection],
    scale_x: float,
    scale_y: float,
    orig_w: int,
    orig_h: int,
) -> list[PersonDetection]:
    """Ölçeklenmiş kişi kutularını orijinal görüntü piksel uzayına geri taşır."""
    # Ölçek değişmediyse fazladan dönüşüm yapmadan listeyi koru
    if math.isclose(scale_x, 1.0) and math.isclose(scale_y, 1.0):
        return detections
    projected: list[PersonDetection] = []
    for det in detections:
        # Her kutu orijinal en/boy sınırları içine geri projekte edilir
        bbox = scale_box_to_original(det.bbox, scale_x, scale_y, orig_w, orig_h)
        if bbox is not None:
            projected.append(PersonDetection(bbox=bbox, detection_score=det.detection_score))
    return projected


def _project_faces(
    detections: list[FaceDetection],
    scale_x: float,
    scale_y: float,
    orig_w: int,
    orig_h: int,
) -> list[FaceDetection]:
    """Ölçeklenmiş yüz kutularını orijinal görüntü piksel uzayına geri taşır."""
    # Ölçek 1.0 ise orijinal koordinatlar doğrudan döndürülür
    if math.isclose(scale_x, 1.0) and math.isclose(scale_y, 1.0):
        return detections
    projected: list[FaceDetection] = []
    for det in detections:
        # Yüz kutusu orijinal çözünürlüğe geri taşınır (net kırpım için)
        bbox = scale_box_to_original(det.bbox, scale_x, scale_y, orig_w, orig_h)
        if bbox is not None:
            projected.append(FaceDetection(bbox=bbox, confidence=det.confidence))
    return projected


class PersonAgeService:
    """Kişi sayımı (US-05) ve yaş tahmini (US-06) akışını çökmesiz yürüten servis."""

    def __init__(
        self,
        config: PersonAgeConfig | None = None,
        person_detector: PersonDetector | None = None,
        face_detector: FaceDetector | None = None,
        age_estimator: AgeEstimator | None = None,
    ) -> None:
        """Servisi yapılandırma ve isteğe bağlı alt modül enjeksiyonuyla başlatır."""
        self._config = config or PersonAgeConfig()
        # Testlerde mock verilebilmesi için tüm stratejiler dışarıdan enjekte edilebilir
        self._person_detector: PersonDetector = person_detector or YOLOv8PersonDetector(
            config=self._config
        )
        self._face_detector = face_detector or self._default_face_detector()
        self._age_estimator = age_estimator or self._default_age_estimator()

    def _default_face_detector(self) -> FaceDetector | None:
        """Yerel YuNet ağırlığı mevcutsa varsayılan yüz dedektörünü döndürür."""
        candidate = YuNetFaceDetector(config=self._config)
        # Ağırlık henüz indirilmemişse Faz 1 kişi sayımı kesintisiz çalışmaya devam eder
        return candidate if candidate.resolve_weight_path().exists() else None

    def _default_age_estimator(self) -> AgeEstimator | None:
        """Yerel ViT veya ONNX yaş ağırlığı mevcutsa varsayılan yaş tahmincisini döndürür."""
        # Öncelik daha yüksek doğruluklu yerel ViT modeline verilir
        vit_candidate = ViTAgeEstimator(config=self._config)
        if vit_candidate.resolve_model_dir().exists():
            return vit_candidate
        onnx_candidate = OnnxAgeEstimator(config=self._config)
        # Ağırlık yoksa yaş alanı kontrollü biçimde UNAVAILABLE döner
        return onnx_candidate if onnx_candidate.resolve_weight_path().exists() else None

    def _detect_faces_safe(
        self,
        infer_rgb: np.ndarray,
        scale_x: float,
        scale_y: float,
        orig_w: int,
        orig_h: int,
    ) -> tuple[list[FaceDetection] | None, str | None]:
        """Yüz tespitini hata izolasyonu altında çalıştırır ve kutuları orijinale taşır."""
        if self._face_detector is None:
            return None, "Yüz tespit modeli henüz kurulmadığı için yaş tahmini yapılamadı."

        try:
            raw_faces = self._face_detector.detect(infer_rgb)
            projected_faces = _project_faces(raw_faces, scale_x, scale_y, orig_w, orig_h)
            filtered_faces = filter_and_clip_faces(
                detections=projected_faces,
                image_width=orig_w,
                image_height=orig_h,
                confidence_threshold=self._config.face_confidence_threshold,
            )
        except Exception as exc:  # noqa: BLE001 - Yüz hatası kişi sayımını etkilememelidir
            return None, f"Yüz tespiti çalıştırılamadı: {exc}"

        return filtered_faces, None

    def _build_person_item(
        self,
        person_id: int,
        person: PersonDetection,
        match: FaceMatchResult,
        orig_image_rgb: np.ndarray,
        warnings: list[str],
    ) -> PersonAgeItem:
        """Tek bir kişi için yüz eşleşmesine göre yaş tahminini hesaplar."""
        # Yüz bulunamadıysa veya eşleşme belirsizse yaş modeli hiç çağrılmaz
        if match.status != AgeStatus.OK or match.face is None:
            return PersonAgeItem(
                id=person_id,
                bbox=list(person.bbox),
                detection_score=person.detection_score,
                age_estimate=None,
                age_status=match.status,
            )

        # Yaş modeli kurulmamışsa tahmin atlanır ve durum UNAVAILABLE kalır
        if self._age_estimator is None:
            return PersonAgeItem(
                id=person_id,
                bbox=list(person.bbox),
                detection_score=person.detection_score,
                age_estimate=None,
                age_status=AgeStatus.UNAVAILABLE,
            )

        # Yüz kırpımı daha yüksek netlik için orijinal çözünürlüklü görüntüden alınır
        face_crop = crop_face_with_margin(
            image_rgb=orig_image_rgb,
            bbox=match.face.bbox,
            margin_ratio=self._config.face_crop_margin,
            min_size_px=self._config.min_face_size_px,
        )
        if face_crop is None:
            warnings.append(f"Kişi #{person_id} için yüz çözünürlüğü yetersiz; yaş atlandı.")
            return PersonAgeItem(
                id=person_id,
                bbox=list(person.bbox),
                detection_score=person.detection_score,
                age_estimate=None,
                age_status=AgeStatus.UNCERTAIN,
            )

        # Tek kişide yaş tahmini hata verse bile diğer kişilerin sonuçları korunur
        face_coords = list(match.face.bbox)
        try:
            estimate = self._age_estimator.estimate(face_crop)
            return PersonAgeItem(
                id=person_id,
                bbox=list(person.bbox),
                detection_score=person.detection_score,
                age_estimate=estimate,
                age_status=AgeStatus.OK,
                face_bbox=face_coords,
            )
        except Exception as exc:  # noqa: BLE001 - Tek yüz hatası servisi çökertmemelidir
            warnings.append(f"Kişi #{person_id} için yaş tahmini başarısız: {exc}")
            return PersonAgeItem(
                id=person_id,
                bbox=list(person.bbox),
                detection_score=person.detection_score,
                age_estimate=None,
                age_status=AgeStatus.ERROR,
                face_bbox=face_coords,
            )

    def analyze(self, image: Any) -> PersonAgeResult:
        """Görüntüyü analiz eder; hata durumunda dahi çökmeden standart yanıt döner."""
        # Adım 1: Görüntüyü standart RGB dizisine dönüştür ve GIF ilk kare kuralını uygula
        try:
            image_rgb, is_animated_gif = _to_rgb_array(image)
        except Exception as exc:  # noqa: BLE001 - Çökme cezasına karşı tüm girdi hataları izole edilir
            # Geçersiz girdide person_count mutlaka None kalır (0 ile karıştırılmaz)
            return PersonAgeResult(
                status=ModuleStatus.ERROR,
                persons=[],
                person_count=None,
                warnings=[f"Kişi/yaş analizi için görüntü okunamadı: {exc}"],
            )

        warnings: list[str] = []
        if is_animated_gif:
            warnings.append("Çok kareli GIF tespit edildi; yalnızca ilk kare analiz edildi.")

        # Orijinal boyutlar ve gerekirse küçültülmüş çalışma kopyası hazırlanır
        orig_h, orig_w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        infer_rgb, scale_x, scale_y = _prepare_inference_image(
            image_rgb, self._config.max_inference_side
        )

        # Adım 2: Kişi tespiti yap, orijinal piksel uzayına geri dönüştür ve filtrele
        try:
            raw_detections = self._person_detector.detect(infer_rgb)
            projected_persons = _project_persons(raw_detections, scale_x, scale_y, orig_w, orig_h)
            filtered_persons = filter_and_clip_detections(
                detections=projected_persons,
                image_width=orig_w,
                image_height=orig_h,
                confidence_threshold=self._config.person_confidence_threshold,
                min_box_size_px=self._config.min_box_size_px,
            )
        except Exception as exc:  # noqa: BLE001 - Model hataları diğer modülleri ve API'yi çökertmez
            # Ek Madde-1 gereği hiçbir model hatası uygulamayı çökertmemelidir
            warnings.append(f"Kişi tespiti modülü çalıştırılamadı: {exc}")
            return PersonAgeResult(
                status=ModuleStatus.ERROR,
                persons=[],
                person_count=None,
                warnings=warnings,
            )

        # Adım 3: Kişi bulunamadıysa yüz ve yaş adımlarını atlayarak 0 döndür
        if not filtered_persons:
            # Sıfır kişi bulunması hata değil geçerli bir sonuçtur
            return PersonAgeResult(
                status=ModuleStatus.OK,
                persons=[],
                person_count=0,
                warnings=warnings,
            )

        # Adım 4: Yüz tespiti çalıştır; başarısızsa kişi sayımını koruyarak erken dön
        faces, face_warning = self._detect_faces_safe(infer_rgb, scale_x, scale_y, orig_w, orig_h)
        if faces is None:
            fallback_status = (
                AgeStatus.UNAVAILABLE if self._face_detector is None else AgeStatus.ERROR
            )
            if face_warning:
                warnings.append(face_warning)
            return PersonAgeResult(
                status=ModuleStatus.OK,
                persons=[
                    PersonAgeItem(
                        id=idx,
                        bbox=list(det.bbox),
                        detection_score=det.detection_score,
                        age_estimate=None,
                        age_status=fallback_status,
                    )
                    for idx, det in enumerate(filtered_persons, start=1)
                ],
                person_count=len(filtered_persons),
                warnings=warnings,
            )

        # Adım 5: Yüz–kişi eşleştirmesi ve orijinal görüntü üzerinden yaş tahmini
        if self._age_estimator is None:
            warnings.append("Yaş tahmini alt modülü henüz kurulmadığı için tahmin atlandı.")

        matches = match_faces_to_persons(
            persons=filtered_persons,
            faces=faces,
            min_containment=self._config.face_match_min_containment,
            ambiguity_margin=self._config.face_match_ambiguity_margin,
        )
        persons = [
            self._build_person_item(idx, det, match, image_rgb, warnings)
            for idx, (det, match) in enumerate(zip(filtered_persons, matches), start=1)
        ]

        # Yüzsüz veya belirsiz eşleşen kişiler varsa özet bilgi uyarısı ekle
        missing_face_count = sum(1 for m in matches if m.status == AgeStatus.UNAVAILABLE)
        if missing_face_count > 0:
            warnings.append(
                f"{len(persons)} kişiden {missing_face_count}'i için görünür yüz tespit edilemedi."
            )

        return PersonAgeResult(
            status=ModuleStatus.OK,
            persons=persons,
            person_count=len(persons),
            warnings=warnings,
        )
