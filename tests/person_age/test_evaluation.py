"""Değerlendirme metrikleri, manifest yükleme ve raporlama white-box testleri."""

import json
from pathlib import Path

import numpy as np

from backend.person_age.estimators.age_estimator import build_age_estimate
from backend.person_age.evaluation import (
    EvaluationSample,
    _extract_age_fields,
    _parse_age_range,
    evaluate_dataset,
    evaluate_sample,
    format_evaluation_report,
    load_manifest,
    main,
)
from backend.person_age.schemas import (
    AgeEstimate,
    FaceDetection,
    ModuleStatus,
    PersonDetection,
)
from backend.person_age.service import PersonAgeService


class _MappedPersonDetector:
    """Örnek görüntü boyutuna göre kişi tespiti veya hata döndüren test dedektörü."""

    def __init__(self, fail_widths: set[int] | None = None) -> None:
        # Belirli genişlikteki görüntülerde hata fırlatarak hata sayımı sınanır
        self._fail_widths = fail_widths or set()

    def detect(self, image_rgb: np.ndarray) -> list[PersonDetection]:
        """Görüntü genişliğine göre 0, 1 veya 2 kişi döndürür."""
        # Hata genişliklerinde model hatası simüle edilir
        width = int(image_rgb.shape[1])
        if width in self._fail_widths:
            raise RuntimeError("Ölçüm hata senaryosu")
        # 200px boş, 300px tek kişi, diğerleri iki kişi döndürür
        if width == 200:
            return []
        if width == 300:
            return [PersonDetection(bbox=(20.0, 20.0, 120.0, 220.0), detection_score=0.92)]
        return [
            PersonDetection(bbox=(10.0, 20.0, 110.0, 220.0), detection_score=0.91),
            PersonDetection(bbox=(150.0, 20.0, 250.0, 220.0), detection_score=0.89),
        ]


class _MappedFaceDetector:
    """Yalnızca ilk kişiye ait yüzü döndüren test yüz dedektörü."""

    def detect(self, image_rgb: np.ndarray) -> list[FaceDetection]:
        """300px veya 400px genişlikte yalnızca ilk kişide yüz döndürür."""
        # Genişliğe göre yüzlü ve yüzsüz karma senaryo oluşturulur
        width = int(image_rgb.shape[1])
        if width in (300, 400):
            return [FaceDetection(bbox=(45.0, 35.0, 95.0, 95.0), confidence=0.95)]
        return []


class _ConstantAgeEstimator:
    """Değerlendirme metriklerini doğrulamak için sabit 30 yaş döndüren tahminci."""

    def estimate(self, face_crop_rgb: np.ndarray) -> AgeEstimate:
        """`value=30, range='25-35'` döndürür."""
        # Metrik matematiğini deterministik test etmek için sabit tahmin döner
        return build_age_estimate(30)


def test_evaluate_dataset_computes_exact_count_age_mae_and_null_rate() -> None:
    """Sayım MAE, yaş MAE, aralık isabeti ve yüzsüz null oranı doğru hesaplanır."""
    # Üç senaryolu küçük kontrollü test seti hazırlanır
    service = PersonAgeService(
        person_detector=_MappedPersonDetector(),
        face_detector=_MappedFaceDetector(),
        age_estimator=_ConstantAgeEstimator(),
    )
    samples = [
        # 0 kişili senaryo (tam eşleşme)
        EvaluationSample(sample_id="s_empty", expected_person_count=0, scenario="empty"),
        # 1 kişili görünür yüz (beklenen yaş 28 -> hata 2.0, aralık 25-35 içinde)
        EvaluationSample(
            sample_id="s_one",
            expected_person_count=1,
            expected_ages=[28],
            scenario="single",
        ),
        # 2 kişiden 1'i yüzlü (yaş 34 -> hata 4.0), 1'i yüzsüz (null beklenir)
        EvaluationSample(
            sample_id="s_mixed",
            expected_person_count=2,
            expected_ages=[34],
            expected_no_face_count=1,
            scenario="mixed",
        ),
    ]
    # Her örnek için bellek içi yapay görüntüler eşlenir
    images = {
        "s_empty": np.zeros((200, 200, 3), dtype=np.uint8),
        "s_one": np.zeros((260, 300, 3), dtype=np.uint8),
        "s_mixed": np.zeros((260, 400, 3), dtype=np.uint8),
    }

    summary = evaluate_dataset(service, samples, images_by_id=images)

    # Genel metriklerin elle hesaplanan değerlerle birebir örtüştüğü kontrol edilir
    assert summary.total_samples == 3
    assert summary.successful_samples == 3
    assert summary.error_samples == 0
    # Sayım hatası sıfır ve tam eşleşme %100 olmalıdır
    assert summary.count_mae == 0.0
    assert summary.exact_count_accuracy == 1.0
    # Yaş ve yüzsüz null metrikleri elle hesaplanan değerlerle doğrulanır
    assert summary.age_sample_count == 2
    assert summary.age_mae == 3.0
    assert summary.range_hit_rate == 1.0
    assert summary.missing_face_null_rate == 1.0

    # Markdown raporu tüm ana başlıkları ve senaryoları içermelidir
    report = format_evaluation_report(summary)
    assert "K3 Kişi & Yaş Değerlendirme Raporu" in report
    assert "`empty`" in report and "`mixed`" in report


def test_evaluate_handles_missing_files_and_model_errors_gracefully(tmp_path: Path) -> None:
    """Eksik dosya, yolsuz örnek ve model hataları değerlendirmeyi çökertmez."""
    # Genişliği 300px olan görüntüde kasıtlı model hatası tetiklenir
    service = PersonAgeService(
        person_detector=_MappedPersonDetector(fail_widths={300}),
        face_detector=_MappedFaceDetector(),
        age_estimator=_ConstantAgeEstimator(),
    )

    # image ve image_path verilmemiş örnek kontrollü hata döner
    no_input = evaluate_sample(service, EvaluationSample(sample_id="no_img", expected_person_count=1))
    assert no_input.status == ModuleStatus.ERROR
    assert no_input.predicted_count is None

    # Diskte bulunmayan dosya okunamadığında hata sayılır, istisna fırlatılmaz
    missing_file = evaluate_sample(
        service,
        EvaluationSample(
            sample_id="missing_file",
            image_path=str(tmp_path / "yok.jpg"),
            expected_person_count=1,
        ),
    )
    # Dosya hatası modül düzeyinde ERROR durumu üretir
    assert missing_file.status == ModuleStatus.ERROR

    # Model hatası oluşan örnekte error_samples artar; boş veri setinde metrikler None kalır
    model_err = evaluate_sample(
        service,
        EvaluationSample(sample_id="err_model", expected_person_count=1),
        image=np.zeros((260, 300, 3), dtype=np.uint8),
    )
    # Hatalı örnekte sayım sonucu None olmalıdır
    assert model_err.status == ModuleStatus.ERROR
    assert model_err.predicted_count is None

    # Boş örnek listesinde sahte sıfır yerine None metrikler beklenir
    empty_summary = evaluate_dataset(service, [])
    assert empty_summary.count_mae is None
    assert empty_summary.age_mae is None


def test_manifest_loading_and_cli_runner(tmp_path: Path, capsys) -> None:
    """JSON manifest yüklenir ve CLI ölçüm raporu üreterek 0 çıkış kodu döner."""
    img_path = tmp_path / "blank.png"
    # Diskte küçük bir boş görüntü dosyası oluşturulur
    from PIL import Image

    Image.new("RGB", (120, 120), color=(200, 200, 200)).save(img_path)
    manifest_path = tmp_path / "manifest.json"
    # Tek örnekli geçici JSON manifest diske yazılır
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "sample_id": "cli_blank",
                    "image_path": str(img_path),
                    "expected_person_count": 0,
                    "scenario": "empty",
                }
            ]
        ),
        encoding="utf-8",
    )

    # Manifest okuma fonksiyonu kayıtları doğru şemayla yüklemelidir
    loaded = load_manifest(manifest_path)
    assert len(loaded) == 1
    assert loaded[0].sample_id == "cli_blank"

    # CLI giriş noktası raporu stdout'a basıp 0 döndürmelidir
    exit_code = main(["--manifest", str(manifest_path)])
    captured = capsys.readouterr()
    # Başarılı CLI çıkışı ve özet metni doğrulanır
    assert exit_code == 0
    assert "Toplam örnek: 1" in captured.out


def test_age_parsing_helpers_handle_open_ended_and_dict_formats() -> None:
    """`'60+'`, sözlük, tam sayı ve geçersiz yaş aralıkları güvenle çözümlenir."""
    # Üst ucu açık '60+' ve geçersiz aralık metinleri sınanır
    assert _parse_age_range("60+") == (60, 110)
    assert _parse_age_range("bilinmiyor") is None
    assert _parse_age_range("a-b") is None

    # None, int ve sözlük biçimleri ayrı ayrı test edilir
    assert _extract_age_fields(None) == (None, None)
    assert _extract_age_fields(42) == (42, None)
    assert _extract_age_fields({"value": 65, "range": "60+"}) == (65, (60, 110))
