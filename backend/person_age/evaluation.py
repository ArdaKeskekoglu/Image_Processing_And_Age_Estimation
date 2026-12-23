"""Kişi sayımı ve yaş tahmini için kontrollü ölçüm ve raporlama modülü (Faz 4)."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from backend.person_age.schemas import AgeStatus, ModuleStatus, PersonAgeResult
from backend.person_age.service import PersonAgeService


class EvaluationSample(BaseModel):
    """Tek bir değerlendirme görüntüsü için yer gerçeği (ground-truth) kaydı."""

    # Örnek kimliği ve isteğe bağlı disk yolu
    sample_id: str
    # Bellek içi görüntü verilirse dosya yolu boş bırakılabilir
    image_path: str | None = None
    # Beklenen toplam kişi sayısı ve varsa bilinen görünür yüz yaşları
    expected_person_count: int = Field(ge=0)
    # Soldan sağa kişi sırasıyla bilinen görünür yüz yaşları
    expected_ages: list[int] = Field(default_factory=list)
    # Yüzü görünmeyen kişi sayısı doğrulaması ve senaryo etiketi
    expected_no_face_count: int | None = Field(default=None, ge=0)
    scenario: str = "general"


class SampleEvaluation(BaseModel):
    """Tek görüntü üzerinde ölçülen sayım, yaş ve gecikme sonucu."""

    # Örnek kimliği, senaryosu ve servis çalışma durumu
    sample_id: str
    scenario: str
    status: ModuleStatus
    # Kişi sayımı karşılaştırma alanları
    expected_count: int
    # Modül hatasında tahmin edilen kişi sayısı None kalır
    predicted_count: int | None
    count_abs_error: int | None
    exact_count_match: bool
    # Yaş tahmini hataları, aralık isabetleri ve yüzsüz null sayımları
    age_errors: list[float] = Field(default_factory=list)
    range_hits: int = 0
    # Aralık kontrolü yapılan toplam görünür yüz sayısı
    range_total: int = 0
    no_face_null_hits: int = 0
    no_face_expected: int = 0
    # Tek görüntü çıkarım süresi (ms) ve hata açıklaması
    latency_ms: float
    error_message: str | None = None


class EvaluationSummary(BaseModel):
    """Tüm veri seti ölçümünün toplu ve senaryo bazlı özet metrikleri."""

    # Genel örnek sayıları (başarılı ve hatalı çalışma ayrımı)
    total_samples: int
    successful_samples: int
    # Hatalı çalışan örnek sayısı ayrı izlenir
    error_samples: int
    # Ölçüm yapılamadıysa metrikler None kalır; sahte doğruluk üretilmez
    count_mae: float | None
    exact_count_accuracy: float | None
    # Yaş MAE, aralık isabet oranı ve yüzsüz null korunma oranı
    age_mae: float | None
    # Yaş hatası hesaplanan toplam yüz sayısı
    age_sample_count: int
    range_hit_rate: float | None
    missing_face_null_rate: float | None
    # Ortalama işlem süresi ve senaryo bazlı alt kırılımlar
    avg_latency_ms: float
    by_scenario: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Örnek bazlı ayrıntılı ölçüm kayıtları
    samples: list[SampleEvaluation] = Field(default_factory=list)


def _parse_age_range(range_text: str) -> tuple[int, int] | None:
    """`'25-32'` veya `'60+'` biçimindeki aralık metnini sayısal sınırlara çevirir."""
    # Başındaki ve sonundaki boşluklar temizlenir
    cleaned = range_text.strip()
    # Üst ucu açık yaş grupları (ör. '60+') 110 üst sınırıyla temsil edilir
    if cleaned.endswith("+") and cleaned[:-1].isdigit():
        return (int(cleaned[:-1]), 110)
    # Tire içermeyen metin geçerli bir aralık olarak kabul edilmez
    if "-" not in cleaned:
        return None
    # Yalnızca ilk tire üzerinden alt ve üst sınır ayrıştırılır
    parts = cleaned.split("-", maxsplit=1)
    # Her iki sınır tam sayıysa (alt, üst) ikilisi döndürülür
    if parts[0].strip().isdigit() and parts[1].strip().isdigit():
        return (int(parts[0].strip()), int(parts[1].strip()))
    return None


def _extract_age_fields(age_estimate: Any) -> tuple[int | None, tuple[int, int] | None]:
    """Tahmin nesnesinden nokta yaş değerini ve yaş aralığını çıkarır."""
    # Null veya desteklenmeyen yaş değerleri güvenle elenir
    if age_estimate is None:
        return None, None
    # Doğrudan tam sayı verilmişse yalnızca nokta değeri okunur
    if isinstance(age_estimate, int):
        return age_estimate, None
    # Sözlük veya Pydantic nesnesinden değer ve aralık alanları okunur
    if isinstance(age_estimate, dict):
        # JSON sözlüğü biçimindeki yaş alanları okunur
        val = age_estimate.get("value")
        rng = age_estimate.get("range")
    else:
        # Pydantic AgeEstimate nesnesinden nitelik olarak okunur
        val = getattr(age_estimate, "value", None)
        rng = getattr(age_estimate, "range", None)

    # Sayısal değer ve aralık metni ayrı ayrı çözümlenir
    parsed_val = int(val) if isinstance(val, (int, float)) else None
    parsed_rng = _parse_age_range(rng) if isinstance(rng, str) else None
    return parsed_val, parsed_rng


def _evaluate_age_metrics(
    sample: EvaluationSample,
    result: PersonAgeResult,
) -> tuple[list[float], int, int, int, int]:
    """Görünür yüz yaş hatalarını ve yüzsüz kişilerde null korunmasını ölçer."""
    # Yalnızca yaş tahmini üretilmiş (OK) kişiler bilinen yaş listesiyle karşılaştırılır
    estimated_items = [p for p in result.persons if p.age_status == AgeStatus.OK]
    age_errors: list[float] = []
    range_hits = 0
    range_total = 0

    for expected_age, item in zip(sample.expected_ages, estimated_items):
        # Gerçek yaş ile tahmin arasındaki mutlak hata ve aralık isabeti hesaplanır
        val, bounds = _extract_age_fields(item.age_estimate)
        if val is not None:
            # Mutlak yaş hatası örnek hataları listesine eklenir
            age_errors.append(abs(float(val) - float(expected_age)))
        if bounds is not None:
            # Gerçek yaşın tahmin edilen aralık sınırları içinde kalması ölçülür
            range_total += 1
            if bounds[0] <= expected_age <= bounds[1]:
                range_hits += 1

    # Yüzü görünmeyen kişilerde age_estimate alanının None kaldığı doğrulanır
    expected_no_face = sample.expected_no_face_count or 0
    actual_null_no_face = sum(
        1
        for p in result.persons
        if p.age_status in (AgeStatus.UNAVAILABLE, AgeStatus.UNCERTAIN)
        and p.age_estimate is None
    )
    # Beklenen yüzsüz kişi sayısından fazlası taşma yapmayacak biçimde kırpılır
    no_face_hits = min(expected_no_face, actual_null_no_face)
    return age_errors, range_hits, range_total, no_face_hits, expected_no_face


def evaluate_sample(
    service: PersonAgeService,
    sample: EvaluationSample,
    image: Any = None,
) -> SampleEvaluation:
    """Tek bir örneği çalıştırıp sayım, yaş ve gecikme metriklerini döndürür."""
    # Çıkarım süresini ölçmek için yüksek çözünürlüklü sayaç başlatılır
    start = time.perf_counter()
    loaded_image = image

    # Bellek içi görüntü verilmemişse disk yolundan okumayı dene (çökme izole edilir)
    if loaded_image is None:
        if not sample.image_path:
            # Ne bellek görüntüsü ne de dosya yolu yoksa kontrollü hata kaydı döndürülür
            return SampleEvaluation(
                sample_id=sample.sample_id,
                scenario=sample.scenario,
                status=ModuleStatus.ERROR,
                expected_count=sample.expected_person_count,
                predicted_count=None,
                count_abs_error=None,
                exact_count_match=False,
                latency_ms=0.0,
                error_message="image veya image_path sağlanmadı.",
            )
        try:
            # Görsel bellek kopyasına alınarak dosya tanıtıcısı hemen kapatılır
            with Image.open(sample.image_path) as img:
                img.load()
                loaded_image = img.copy()
        except Exception as exc:  # noqa: BLE001 - Eksik/bozuk dosya değerlendirmeyi durdurmaz
            # Dosya okuma hatası toplam hata sayacına işlenir ve akış devam eder
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return SampleEvaluation(
                sample_id=sample.sample_id,
                scenario=sample.scenario,
                status=ModuleStatus.ERROR,
                expected_count=sample.expected_person_count,
                predicted_count=None,
                count_abs_error=None,
                exact_count_match=False,
                latency_ms=elapsed_ms,
                error_message=f"Görüntü açılamadı: {exc}",
            )

    # Servis çalıştırılır ve toplam süre milisaniye cinsinden ölçülür
    result = service.analyze(loaded_image)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    # Kişi sayımı başarısız olduysa tahmin hatası None bırakılır
    if result.person_count is None:
        # Modül hatasında tahmin sayısı 0 değil None olarak raporlanır
        return SampleEvaluation(
            sample_id=sample.sample_id,
            scenario=sample.scenario,
            status=result.status,
            expected_count=sample.expected_person_count,
            predicted_count=None,
            count_abs_error=None,
            exact_count_match=False,
            latency_ms=elapsed_ms,
            error_message="; ".join(result.warnings) if result.warnings else "Modül hatası",
        )

    # Başarılı sayımda mutlak sayım hatası ve yaş metrikleri toplanır
    abs_error = abs(result.person_count - sample.expected_person_count)
    age_errors, r_hits, r_total, nf_hits, nf_exp = _evaluate_age_metrics(sample, result)

    # Tek örnek değerlendirme sonucu yapılandırılmış modele yazılır
    return SampleEvaluation(
        sample_id=sample.sample_id,
        scenario=sample.scenario,
        status=result.status,
        expected_count=sample.expected_person_count,
        predicted_count=result.person_count,
        count_abs_error=abs_error,
        exact_count_match=(abs_error == 0),
        age_errors=age_errors,
        range_hits=r_hits,
        range_total=r_total,
        no_face_null_hits=nf_hits,
        no_face_expected=nf_exp,
        latency_ms=elapsed_ms,
    )


def evaluate_dataset(
    service: PersonAgeService,
    samples: list[EvaluationSample],
    images_by_id: dict[str, Any] | None = None,
) -> EvaluationSummary:
    """Örnek listesini değerlendirir; genel ve senaryo bazlı özet döner."""
    # Her örnek kendi id eşlemesiyle veya dosya yolu üzerinden çalıştırılır
    images_map = images_by_id or {}
    evaluations = [
        evaluate_sample(service, sample, image=images_map.get(sample.sample_id))
        for sample in samples
    ]

    # Başarılı örnekler ve yaş istatistikleri birleştirilir
    valid_counts = [e for e in evaluations if e.count_abs_error is not None]
    error_count = sum(1 for e in evaluations if e.status == ModuleStatus.ERROR)
    all_age_errors = [err for e in evaluations for err in e.age_errors]
    # Aralık ve yüzsüz doğrulama sayaçları tüm örnekler üzerinden toplanır
    total_range_hits = sum(e.range_hits for e in evaluations)
    total_range_items = sum(e.range_total for e in evaluations)
    total_nf_hits = sum(e.no_face_null_hits for e in evaluations)
    total_nf_exp = sum(e.no_face_expected for e in evaluations)

    # Her senaryo için bağımsız alt özet hesaplanır
    grouped: dict[str, list[SampleEvaluation]] = defaultdict(list)
    for item in evaluations:
        # Örnekler senaryo etiketine göre gruplanır
        grouped[item.scenario].append(item)

    by_scenario: dict[str, dict[str, Any]] = {}
    for scenario, items in sorted(grouped.items()):
        # Senaryo içi geçerli sayımlardan tam eşleşme ve MAE hesaplanır
        sc_valid = [i for i in items if i.count_abs_error is not None]
        by_scenario[scenario] = {
            "samples": len(items),
            # Geçerli örnek yoksa oran alanı sahte 0 yerine None bırakılır
            "exact_count_accuracy": (
                round(sum(1 for i in sc_valid if i.exact_count_match) / len(sc_valid), 4)
                if sc_valid
                else None
            ),
            # Ortalama mutlak sayım hatası 4 ondalık basamağa yuvarlanır
            "count_mae": (
                round(sum(i.count_abs_error or 0 for i in sc_valid) / len(sc_valid), 4)
                if sc_valid
                else None
            ),
        }

    # Örnek yoksa ortalama gecikme 0.0 olarak güvenli biçimde döndürülür
    avg_latency = (
        round(sum(e.latency_ms for e in evaluations) / len(evaluations), 2)
        if evaluations
        else 0.0
    )

    # Toplam özet nesnesi ölçülmemiş alanları None koruyarak oluşturulur
    return EvaluationSummary(
        total_samples=len(evaluations),
        successful_samples=len(valid_counts),
        error_samples=error_count,
        # Genel sayım MAE değeri
        count_mae=(
            round(sum(e.count_abs_error or 0 for e in valid_counts) / len(valid_counts), 4)
            if valid_counts
            else None
        ),
        # Genel tam sayım doğruluğu
        exact_count_accuracy=(
            round(sum(1 for e in valid_counts if e.exact_count_match) / len(valid_counts), 4)
            if valid_counts
            else None
        ),
        # Yalnızca yaş tahmini yapılabilen yüzler üzerinden yaş MAE değeri
        age_mae=(
            round(sum(all_age_errors) / len(all_age_errors), 4)
            if all_age_errors
            else None
        ),
        age_sample_count=len(all_age_errors),
        # Tahmin aralığının gerçek yaşı kapsama oranı
        range_hit_rate=(
            round(total_range_hits / total_range_items, 4)
            if total_range_items > 0
            else None
        ),
        # Yüzü görünmeyen kişilerde null kalma oranı
        missing_face_null_rate=(
            round(total_nf_hits / total_nf_exp, 4)
            if total_nf_exp > 0
            else None
        ),
        avg_latency_ms=avg_latency,
        by_scenario=by_scenario,
        samples=evaluations,
    )


def format_evaluation_report(summary: EvaluationSummary) -> str:
    """Değerlendirme özetini okunabilir Markdown raporuna dönüştürür."""
    # Ölçülmeyen metrikler için tire gösterilir; sahte sıfır yazılmaz
    def _fmt(value: float | None, suffix: str = "") -> str:
        # None değerler okunaklı tire işaretine çevrilir
        return f"{value}{suffix}" if value is not None else "—"

    # Ana özet satırları Markdown liste biçiminde hazırlanır
    lines = [
        "# K3 Kişi & Yaş Değerlendirme Raporu",
        f"- Toplam örnek: {summary.total_samples} (Başarılı: {summary.successful_samples}, Hata: {summary.error_samples})",
        f"- Kişi sayımı MAE: {_fmt(summary.count_mae)} | Tam eşleşme: {_fmt(summary.exact_count_accuracy)}",
        f"- Yaş MAE ({summary.age_sample_count} yüz): {_fmt(summary.age_mae)} | Aralık isabeti: {_fmt(summary.range_hit_rate)}",
        f"- Yüzsüz null korunma oranı: {_fmt(summary.missing_face_null_rate)} | Ort. süre: {summary.avg_latency_ms} ms",
    ]
    # Senaryo kırılımı varsa alt başlık olarak rapora eklenir
    if summary.by_scenario:
        lines.append("\n## Senaryo Kırılımı")
        for scenario, stats in summary.by_scenario.items():
            # Her senaryo tek satırda tam eşleşme ve MAE ile özetlenir
            lines.append(
                f"- `{scenario}`: {stats['samples']} örnek, "
                f"tam eşleşme={_fmt(stats['exact_count_accuracy'])}, MAE={_fmt(stats['count_mae'])}"
            )
    return "\n".join(lines)


def load_manifest(
    manifest_path: str | Path,
    allowed_roots: tuple[Path, ...] | None = None,
) -> list[EvaluationSample]:
    """JSON manifest dosyasından değerlendirme örnek listesini yükler."""
    # Dosya yolu çözümlenir ve isteğe bağlı izinli kök dizinler doğrulanır (path traversal koruması)
    resolved = Path(manifest_path).resolve(strict=True)
    if allowed_roots is not None:
        resolved_roots = [root.resolve() for root in allowed_roots]
        if not any(resolved.is_relative_to(root) for root in resolved_roots):
            raise ValueError("Manifest yolu izinli çalışma veya geçici dizin dışında.")
    if not resolved.is_file() or resolved.suffix.lower() != ".json":
        raise ValueError("Manifest yolu geçerli bir .json dosyası olmalıdır.")
    # UTF-8 JSON içeriği okunup her öğe Pydantic ile doğrulanır
    raw_items = json.loads(resolved.read_text(encoding="utf-8"))
    return [EvaluationSample.model_validate(item) for item in raw_items]


def main(argv: list[str] | None = None) -> int:
    """İzinli test manifesti üzerinde K3 ölçümünü çalıştıran CLI girişi."""
    import tempfile

    # Komut satırı argümanları çözümlenir ve rapor yazdırılır
    parser = argparse.ArgumentParser(description="K3 kişi/yaş ölçüm aracı")
    parser.add_argument("--manifest", required=True, help="JSON test manifest dosyası yolu")
    args = parser.parse_args(argv)

    # CLI manifesti yalnızca çalışma dizini veya sistem geçici dizini altındaki .json dosyalarıyla sınırlandırılır
    samples = load_manifest(
        args.manifest,
        allowed_roots=(Path.cwd(), Path(tempfile.gettempdir())),
    )
    summary = evaluate_dataset(PersonAgeService(), samples)
    print(format_evaluation_report(summary))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
