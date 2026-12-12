# K2 – Faz 2 (US-02) Klasik Sahtecilik Servisi, STD Kanıtları ve K1 Koordinasyon Raporu (`P2-K2`)

> **Durum Ayrımı (Şeffaflık Kuralı):**
> - **İzole K2 Klasik Servisi (US-02):** Tamamlandı, birim ve enjeksiyonlu API entegrasyon testleriyle doğrulandı (`23/23` K2 testi geçti, `backend/forgery` kapsamı `%96`).
> - **Otomatik Sistem Entegrasyonu (`ServiceRegistry.build()`):** Henüz etkinleştirilmedi (`create_classical_analyzer` henüz `backend/forgery/__init__.py` üzerinden ihraç edilmiyor) çünkü K1'in 3 mock testi ekip koordinasyonuyla güncellenmeyi bekliyor. Bu nedenle US-02 **uçtan uca otomatik entegre** olarak değil, **izole + enjeksiyonlu API doğrulamalı** olarak raporlanmaktadır.

---

## 1. US-02 STD Senaryo Kayıtları ve Gerçek Sonuçlar

*(Ortak `docs/11-std-kayit.md` dosyası ekip onayı gerektirdiğinden değiştirilmedi; K2'nin US-02 STD kanıtları burada kayıt altına alındı.)*

| STD / Senaryo ID | Test Türü | Kapsam / Senaryo | Test Fonksiyonu | Gerçek Sonuç |
|---|---|---|---|---|
| **T05 (US-02 Pozitif)** | Birim + Enjeksiyonlu API | Kontrollü copy-move (kopyala-yapıştır) örneğinde algoritma adı (`SIFT`), eşleşme kanıtı ve orijinal piksel uzayında şüpheli bölge `bbox`'ları | `test_controlled_copy_move_detected_with_valid_bboxes`, `test_std_us02_api_copy_move_positive_real_sift_no_mock` | **PASS** (2 bölge çifti `bbox` sınırları içinde tespit edildi) |
| **US-02-R1 (Döndürme)** | Birim | 30° döndürülmüş kopya yama tespiti | `test_rotated_copy_move_region_detected` | **PASS** |
| **US-02-R2 (Ölçekleme)** | Birim | 1.25× ölçeklendirilmiş kopya yama tespiti | `test_scaled_copy_move_region_detected` | **PASS** |
| **US-02-R3 (Parlaklık)** | Birim | 1.18× parlaklık değişimi + JPEG Q=92 sıkıştırma | `test_brightness_adjusted_copy_move_region_detected` | **PASS** |
| **US-02-R4 (Çoklu Bölge)** | Birim | 2 bağımsız kopyalanmış bölge çifti (iteratif RANSAC) | `test_multiple_distinct_copy_move_regions_detected` | **PASS** (`>= 4` bulgu, iki çift de yakalandı) |
| **US-02-N1 (Negatif / Temiz)** | Birim + Enjeksiyonlu API | Manipüle edilmemiş zengin dokulu görüntü | `test_clean_unmanipulated_image_reports_no_copy_move_findings`, `test_std_us02_api_clean_and_low_texture_and_gif_first_frame` | **PASS** (`status=ok`, `findings=[]`, gerçeklik kanıtı değildir uyarısı) |
| **US-02-N2 (Tekrarlayan Desen)** | Birim | Düzenli tekrarlayan doğal benzeri ızgara dokusu (yanlış pozitif sınaması) | `test_repetitive_pattern_rejected_by_ratio_and_geometry_filters` | **PASS** (`findings=[]`) |
| **T06 (Yetersiz Özellik)** | Birim + Enjeksiyonlu API | Düz renkli ve küçük (48×48) düşük dokulu görüntüler | `test_flat_low_texture_image_returns_uncertain`, `test_small_and_low_texture_image_returns_uncertain` | **PASS** (`status=uncertain`, `findings=[]`) |
| **US-02-GIF (İlk Kare)** | Birim + Enjeksiyonlu API | 2 kareli animasyonlu GIF (kare 0 düz, kare 1 copy-move) | `test_jpeg_png_and_animated_gif_first_frame_policy`, `test_std_us02_api_clean_and_low_texture_and_gif_first_frame` | **PASS** (yalnızca kare 0 analiz edildi → `uncertain`) |
| **US-02-ERR (Hata & İzolasyon)** | Birim + Enjeksiyonlu API | Bozuk bayt, boyut uyumsuzluğu, zaman bütçesi, API crash/timeout izolasyonu | `test_corrupt_and_empty_image_bytes_handled_safely`, `test_dimension_mismatch_with_image_info_returns_error`, `test_time_budget_exceeded_returns_uncertain_safely`, `test_api_classical_failure_and_timeout_isolated_from_metadata` | **PASS** (`metadata` korundu, HTTP 200 izole `error` döndü) |

> **Doğruluk vs Kod Kapsamı Ayrımı:** `%96` kod kapsamı yalnızca testlerin kaynak kod satırlarının ne kadarını çalıştırdığını gösterir; gerçek dünya fotoğraflarındaki copy-move algılama doğruluğu (precision/recall) ile karıştırılmamalıdır.

---

## 2. K1 Koordinasyon Hazırlığı (Mock Testleri & `requirements.txt`)

### 2.1. Otomatik Keşif Etkinleştirildiğinde Etkilenecek 3 K1 Testi
`backend/forgery/__init__.py` üzerinden `create_classical_analyzer` ihraç edildiğinde `ServiceRegistry.build()` K2'yi otomatik `"real"` olarak yükleyeceği için şu 3 K1 testi kırılacaktır (K3 eklendiğinde ek 1 test):

1. `tests/unit/test_registry.py::test_default_registry_uses_real_k1_and_mock_k2_k3` (L48–57)
2. `tests/api/test_integration_scenarios.py::test_get_modules_default_phase3_status` (L39–52)
3. `tests/unit/test_analysis_service.py::test_default_service_runs_real_metadata_and_transparent_mocks` (L35–54)
4. *(K3 eklendiğinde ek olarak)* `tests/api/test_endpoints.py::test_t01_valid_jpeg_upload_and_no_disk_persistence` (L73)

**K1 (Yusuf Arda) İçin Önerilen Test Güncellemesi:**
- Mock fallback testleri çıplak `ServiceRegistry.build()` yerine **her zaman `ModuleNotFoundError` döndüren izole bir `module_importer`** enjekte ederek mock davranışını gerçek paket varlığından bağımsız sınamalıdır.
- Gerçek keşif testleri ise `tests/api/test_k2_classical_integration.py` (ve ileride K3 testleri) üzerinden yürütülmelidir.

### 2.2. Ortak `requirements.txt` Bağımlılık Önerisi (Ekip Onayı Bekler)
Ekip onayıyla `requirements.txt` (ve `pyproject.toml`) dosyasına eklenecek K2 klasik modül bağımlılığı:
```text
opencv-python-headless==5.1.0.95
```
*(Python 3.13.0 ve `numpy==2.4.6` ile `.venv` içinde `pip check` ve 108 testle doğrulandı; mevcut K1 paket sürümlerini değiştirmez.)*

---

## 3. Performans Ölçüm Koşulları (CPU, Windows, Python 3.13.0, `max_analysis_dim=1600`)
- Sentetik JPEG Q=85 görüntülerde `tracemalloc` + `time.perf_counter()` ile ölçülmüştür (GPU kullanılmadı):
  - `640×480 (0.3 MP)`: `0.077s`, tepe bellek `2.9 MB`
  - `4000×3000 (12 MP)`: `0.301s`, tepe bellek `11.0 MB`
  - `5000×4000 (20 MP)`: `0.417s`, tepe bellek `11.7 MB`
- Not: Gerçek yüksek dokulu 20 MP fotoğraflarda keypoint sayısı `max_features=4000` tavanıyla sınırlandığından süre 30 sn modül zaman aşımının çok altında kalır.
