# K1 – Faz 5 Yazılım Sınama ve STD Kanıt Raporu (`P5-K1`)

> **Not:** Ortak [docs/11-std-kayit.md](11-std-kayit.md) belgesi ana dosya kısıtı ve K3'ün STD birleştirme sorumluluğu gereği değiştirilmemiştir. Bu rapor K1'in sorumluluğundaki `T01`, `T02`, `T03`, `T04` ve `T09` STD yürütme kanıtlarını, `pytest` White-Box test sonuçlarını ve Selenium UI/Black-Box uçtan uca test sonuçlarını içerir.

- **Yürütme tarihi:** 2026-12-11
- **Uygulama sürümü:** `0.4.0-phase4` (`feature/k1-p5-testing`)
- **Ortam:** Windows (Python `3.14.4`, `pytest 9.2.0`, `pytest-cov 7.1.0`, `selenium 4.55.0`, Headless Chrome `159`)
- **Çalıştırılan komut:** `python -m pytest -v --cov=backend --cov-report=term-missing`
- **Genel gerçek çıktı:** `82 passed, 1 warning in 7.53s` (`anyio` eklentisinden `PytestRemovedIn10Warning`); toplam `backend` kapsamı **%99** (`969` ifade, `8` eksik).

---

## 1. K1 STD Senaryo Kayıtları (K3 Birleştirmesi İçin Hazır)

| ID | US | Fixture / Ön Koşul | Adımlar | Beklenen | Gerçek | Durum | Kanıt / Tarih / Sürüm |
|---|---|---|---|---|---|---|---|
| T01 | US-01 | Sentetik bellek içi / `tmp_path` JPEG (`160×120`, `std_t01.jpg`, `e2e_t01.jpg`); uygulama çalışır | JPEG seç, önizlemeyi gör, `POST /api/analyze` başlat | Geçerli önizleme ve şemaya uygun sonuç | `200 OK`, önizleme ve 4 sonuç kartı açıldı, `format=JPEG`, diske kayıt yok | **Pass** | `tests/api/test_k1_std_suite.py::test_std_t01_us01_jpeg_upload_and_analyze` + `tests/e2e/test_selenium_ui.py::test_e2e_t01_jpeg_upload_preview_and_results` (2026-12-11, `0.4.0-phase4`) |
| T02 | US-01 | Sentetik PNG (`120×90`) ve 3 kareli animasyonlu GIF (`96×72`) | PNG ve GIF yükle, analiz başlat | PNG açılır; GIF ilk kare uyarısı görünür | PNG `200 OK`; GIF seçilince `#gifNotice` göründü, API `frame_analyzed=0`, `is_animated=True` ve uyarı döndü | **Pass** | `tests/api/test_k1_std_suite.py::test_std_t02_us01_png_and_gif_first_frame_warning` + `tests/e2e/test_selenium_ui.py::test_e2e_t02_animated_gif_shows_first_frame_notice_and_results` (2026-12-11, `0.4.0-phase4`) |
| T03 | US-01 | Sahte `.jpg` düz metin ve kesik/bozuk JPEG (`std_t03_fake.jpg`, `std_t03_corrupt.jpg`) | Dosyayı yükle, analiz başlat | Kontrollü ret (`400`) ve anlaşılır hata mesajı | `400 INVALID_IMAGE` döndü; UI `#errorBanner` hata mesajı gösterdi, sonuç ekranı gizli kaldı | **Pass** | `tests/api/test_k1_std_suite.py::test_std_t03_us01_corrupt_jpeg_and_fake_extension_rejected` + `tests/e2e/test_selenium_ui.py::test_e2e_t03_fake_jpeg_displays_400_error_banner` (2026-12-11, `0.4.0-phase4`) |
| T04 | US-01 | Boyut/MP sınırı üstü sentetik dosya (`std_t04_large.jpg`, `std_t04_highres.png`, `e2e_t04_overlimit.png`) | Limit üstü dosyayı gönder | `413` / boyut veya çözünürlük uyarısı | `413 FILE_TOO_LARGE` ve `413 IMAGE_RESOLUTION_EXCEEDED` döndü; UI `#errorBanner` `FILE_TOO_LARGE` gösterdi | **Pass** | `tests/api/test_k1_std_suite.py::test_std_t04_us01_oversized_file_and_resolution_rejected_413` + `tests/e2e/test_selenium_ui.py::test_e2e_t04_oversized_file_displays_413_error_banner` (2026-12-11, `0.4.0-phase4`) |
| T09 | US-04 | AI etiketli PNG (`Software: Stable Diffusion WebUI` / `Midjourney`), etiketsiz JPEG ve bozuk XMP PNG | Üç fixture'ı sırayla analiz et | Doğru alan/değer (`found`), bulunamadı (`not_found`) ve okunamadı (`unreadable`) ayrımı | UI ve API'de `found` (vurgulu satır), `not_found` (gerçeklik kanıtı değildir uyarısı) ve `unreadable` (`error`, HTTP 200 izole) ayrıştı | **Pass** | `tests/api/test_k1_std_suite.py::test_std_t09_us04_tagged_untagged_and_unreadable_metadata` + `tests/e2e/test_selenium_ui.py::test_e2e_t09_metadata_found_not_found_and_unreadable_in_ui` (2026-12-11, `0.4.0-phase4`) |
| T05–T08 | US-02/03 | K2 gerçek modülü (`backend/forgery`) bekleniyor | — | 05-test-ve-kalite.md | — | **Çalıştırılmadı (K2 bekleniyor)** | K2 teslimatı sonrası yürütülecek |
| T10–T12 | US-05/06 | K3 gerçek modülü (`backend/person_age`) bekleniyor | — | 05-test-ve-kalite.md | — | **Çalıştırılmadı (K3 bekleniyor)** | K3 teslimatı sonrası yürütülecek |

---

## 2. Test Türü Ayrımı ve Kapsam Kanıtı

[docs/05-test-ve-kalite.md](05-test-ve-kalite.md) doğrultusunda **White-Box (`pytest`)** ve **UI / Black-Box (`Selenium`)** testleri ayrı raporlanır:

| Kategori | Dosyalar | Test Sayısı | Sonuç |
|---|---|---:|---|
| **White-Box Birim Testleri (`pytest`)** | `tests/unit/test_validators.py`, `test_metadata.py`, `test_analysis_service.py`, `test_registry.py`, `test_timeout_and_resilience.py`, `test_whitebox_k1_branches.py` | 41 | **41 / 41 Pass** |
| **API & Kontrat Testleri (`pytest`)** | `tests/contract/test_api_contract.py`, `tests/api/test_endpoints.py`, `test_k1_std_suite.py`, `test_integration_scenarios.py`, `test_phase4_integration.py` | 34 | **34 / 34 Pass** |
| **UI / Black-Box E2E Testleri (`Selenium` + Headless Chrome)** | `tests/e2e/test_selenium_ui.py` (`T01–T04`, `T09`, sağlık/modül şeridi, mobil `375×812` taşmasız düzen & temizle) | 7 | **7 / 7 Pass** |
| **Toplam** | — | **82** | **82 / 82 Pass** |

### Modül Bazlı Satır Kapsamı (`pytest --cov=backend`)

| Dosya | İfade | Eksik | Kapsam |
|---|---:|---:|---:|
| `backend/app/config.py` | 49 | 0 | **%100** |
| `backend/app/main.py` | 79 | 0 | **%100** |
| `backend/app/mocks.py` | 22 | 0 | **%100** |
| `backend/app/services.py` | 130 | 0 | **%100** |
| `backend/app/validators.py` | 60 | 0 | **%100** |
| `backend/schemas/__init__.py` | 3 | 0 | **%100** |
| `backend/schemas/analysis.py` | 184 | 0 | **%100** |
| `backend/schemas/interfaces.py` | 30 | 0 | **%100** |
| `backend/app/metadata.py` | 232 | 4 | **%98** |
| `backend/app/registry.py` | 180 | 4 | **%98** |
| **Toplam (`backend`)** | **969** | **8** | **%99** |

---

## 3. Açık Riskler
- `T05–T08` (K2) ve `T10–T12` (K3) gerçek model STD senaryoları, K2 ve K3 modülleri `origin`'e eklendiğinde K2/K3 ile birlikte yürütülmelidir.
- Selenium testleri şu an K1'in gerçek doğrulama + metadata modülleri ve K2/K3'ün açıkça etiketli mock durumlarıyla geçmiştir; K2/K3 birleştikten sonra tam 6 US regresyon koşusu tekrarlanmalıdır.
- SonarQube için XML kapsam raporu gerektiğinde `python -m pytest --cov=backend --cov-report=xml` komutuyla üretilebilir (`coverage.xml` `.gitignore` kapsamındadır).
