"""K1 FastAPI orkestrasyonu ve ortak şemalarla uyumlu K3 adaptör katmanı."""

from io import BytesIO
from typing import Any

from PIL import Image

from backend.person_age.config import PersonAgeConfig
from backend.person_age.evaluation import _parse_age_range
from backend.person_age.schemas import (
    AgeStatus,
    ModuleStatus,
    PersonAgeItem,
    PersonAgeResult,
)
from backend.person_age.service import PersonAgeService


def _map_age_estimate_to_k1(item: PersonAgeItem, age_estimate_cls: Any) -> Any:
    """K3 yaş tahminini K1 `AgeEstimate(estimated_age, range_min, range_max)` biçimine çevirir."""
    # Hatalı veya kullanılamaz durumda K1 sözleşmesi age_estimate=None zorunlu kılar
    if item.age_status in (AgeStatus.UNAVAILABLE, AgeStatus.ERROR) or item.age_estimate is None:
        return None

    # Nokta tahmin ve aralık metni çıkarılır
    val = getattr(item.age_estimate, "value", None)
    rng = getattr(item.age_estimate, "range", None)
    # Metin aralığı K1 şemasının beklediği sayısal alt/üst sınırlara çevrilir
    bounds = _parse_age_range(rng) if isinstance(rng, str) else None
    range_min = bounds[0] if bounds is not None else None
    range_max = bounds[1] if bounds is not None else None

    # En az bir sayısal tahmin veya aralık üretilmiş olmalıdır
    if val is None and bounds is None:
        return None

    # K1 şeması standart olarak yıl birimi ("years") kullanır
    return age_estimate_cls(
        estimated_age=float(val) if val is not None else None,
        range_min=range_min,
        range_max=range_max,
        unit="years",
    )


def _to_k1_person_age_output(
    result: PersonAgeResult,
    analysis_mod: Any,
    interfaces_mod: Any,
) -> Any:
    """K3 `PersonAgeResult` çıktısını K1 `PersonAgeOutput` şemasına dönüştürür."""
    # K1 modüllerindeki ortak enum ve şema sınıfları alınır
    status_enum = analysis_mod.ModuleStatus
    person_cls = analysis_mod.PersonResult
    age_cls = analysis_mod.AgeEstimate
    output_cls = interfaces_mod.PersonAgeOutput

    mapped_status = status_enum(result.status.value)
    # Hata veya kullanılamaz durumda K1 kuralı person_count=None ve persons=[] ister
    if mapped_status in (status_enum.ERROR, status_enum.UNAVAILABLE):
        return output_cls(
            status=mapped_status,
            persons=[],
            person_count=None,
            warnings=list(result.warnings),
        )

    mapped_persons = []
    for item in result.persons:
        # Her kişi kaydı K1 `PersonResult` ve `face_bbox` sözleşmesine çevrilir
        mapped_age = _map_age_estimate_to_k1(item, age_cls)
        mapped_age_status = status_enum(item.age_status.value)
        # Yaş dönüştürülemediyse OK yerine UNCERTAIN durumu korunur
        if mapped_age is None and mapped_age_status == status_enum.OK:
            mapped_age_status = status_enum.UNCERTAIN

        # Kutu ve yüz kutusu orijinal piksel uzayında tuple olarak aktarılır
        mapped_persons.append(
            person_cls(
                id=item.id,
                bbox=tuple(item.bbox),
                detection_score=item.detection_score,
                age_estimate=mapped_age,
                age_status=mapped_age_status,
                face_bbox=tuple(item.face_bbox) if item.face_bbox is not None else None,
            )
        )

    # K1 ortak çıkış sözleşmesiyle tam uyumlu yanıt nesnesi döndürülür
    return output_cls(
        status=mapped_status,
        persons=mapped_persons,
        person_count=result.person_count,
        warnings=list(result.warnings),
    )


class K1PersonAgeAnalyzer:
    """K1 `ServiceRegistry` ve `AnalysisService` ile doğrudan çalışan adaptör."""

    # K1 kayıt defteri gerçek modülü mock'tan bu bayraklarla ayırır
    is_mock: bool = False

    def __init__(self, service: PersonAgeService | None = None) -> None:
        """İç `PersonAgeService` örneğiyle adaptörü başlatır."""
        # Test veya özel yapılandırma için servis dışarıdan enjekte edilebilir
        self._service = service or PersonAgeService()

    def analyze(self, image_bytes: bytes, image_info: Any = None) -> Any:
        """Ham görüntü baytlarını çözüp K1 `PersonAgeOutput` sözleşmesinde döndürür."""
        # Girdi baytları bellek içinde PIL görüntüsüne çevrilir; hata çökmesiz yakalanır
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                # Çok kareli GIF'lerde ilk kare (kare 0) okunur
                if getattr(img, "is_animated", False):
                    img.seek(0)
                img.load()
                loaded_image = img.copy()
            # K3 iç servisi üzerinden kişi sayımı ve yaş tahmini çalıştırılır
            result = self._service.analyze(loaded_image)
        except Exception as exc:  # noqa: BLE001 - Adaptör hata izolasyonu (çökme önleme)
            # Bozuk bayt durumunda K1 sözleşmesine uygun ERROR yanıtı hazırlanır
            result = PersonAgeResult(
                status=ModuleStatus.ERROR,
                persons=[],
                person_count=None,
                warnings=[f"K3 modülü görüntüyü işleyemedi: {exc}"],
            )

        # K1 ortak şemaları repoda mevcutsa birebir `PersonAgeOutput` döndürülür
        try:
            from backend.schemas import analysis as k1_analysis
            from backend.schemas import interfaces as k1_interfaces
        except ImportError:
            # Yalnızca K3 klasörü tek başına çalışırken yerel `PersonAgeResult` döner
            return result

        # Ortak şema mevcutsa birebir K1 `PersonAgeOutput` dönüşümü yapılır
        return _to_k1_person_age_output(result, k1_analysis, k1_interfaces)


def create_person_age_analyzer(config: PersonAgeConfig | None = None) -> K1PersonAgeAnalyzer:
    """K1 `ServiceRegistry._resolve_person_age` tarafından çağrılan fabrika fonksiyonu."""
    # `backend/app/registry.py` bu fonksiyonu otomatik keşfedip gerçek K3 modülünü yükler
    service = PersonAgeService(config=config)
    return K1PersonAgeAnalyzer(service=service)
