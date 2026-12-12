# K2 – Faz 6 Yazılım Kalitesi, Refactoring ve SonarQube Hazırlık Raporu (`P6-K2`)

> **Durum Ayrımı:**
> - **K2 Yerel Kalite İyileştirmesi (Faz 6):** Tamamlandı (`135/135` test geçti, `backend/forgery` kapsamı `%99.7`, genel `backend` `%99`, `coverage.xml` geçerli).
> - **Gerçek SonarQube Sunucu Taraması & Ortak Entegrasyon:** Yerel ortamda SonarQube sunucusu çalıştırılmamıştır (gerçek tarama yapılmış gibi raporlanmamaktadır); gerçek SonarQube kalite kapısı ekran çıktısı ve ortak sistem entegrasyonu son entegrasyon sorumlusuna / K3 kalite taramasına bırakılmıştır.

---

## 1. Tespit Edilen Gerçek Kalite Sorunları ve Yapılan Refactoring İşlemleri

Ek paket kurulmadan Python `ast` statik analizi ile `backend/forgery/` dosyaları (karmaşıklık, satır uzunluğu, iç içe derinlik, duplikasyon, tip güvenliği, thread-safety) incelendi ve yalnızca gerçek bulgular giderildi:

| Dosya / Fonksiyon | Tespit Edilen Sorun | Yapılan Kontrollü Refactoring | Önce (Satır / CC / Derinlik) | Sonra (Satır / CC / Derinlik) |
|---|---|---|---|---|
| `classical_sift.py::analyze` | Gereğinden uzun fonksiyon ve yüksek döngüsel karmaşıklık (SonarQube >15 riski) | `_build_pair_findings` ve `_extract_geometric_findings` yardımcılarına bölündü | `220 / CC=25 / depth=3` | **`134 / CC=11 / depth=1`** |
| `classical_sift.py::_filter_non_self_matches` | İç içe eşleşme filtreleme karmaşıklığı | `_select_best_pair_for_keypoint` yardımcısı ayrıldı | `49 / CC=14 / depth=3` | **`30 / CC=6 / depth=2`** |
| `ai_detectors.py::analyze` | 3 ayrı yerde birebir tekrarlanan 10 satırlık `AIModelResult` hata dönüş bloğu | Ortak `_build_failure_result(status, error_detail)` yardımcısı oluşturuldu | `65 / CC=9 / 3× duplikasyon` | **`47 / CC=9 / 0 duplikasyon`** |
| `ai_detectors.py::_ensure_loaded` | Çift-kilit (double-checked locking) içinde tekrarlanan durum kontrolü | `_get_cached_state()` yardımcısına çekildi | `34 / CC=12 / depth=3` | **`31 / CC=8 / depth=3`** |
| `image_loader.py::load_image_for_forgery` | Çözme, boyut doğrulama ve ölçekleme tek fonksiyonda birleşik | `_validate_decoded_dimensions` ve `_resize_if_needed` ayrıldı | `69 / CC=17 / depth=3` | **`49 / CC=11 / depth=3`** |

- **Korunan Davranış Doğrulaması (Deterministik SIFT Karşılaştırması, 5 tekrar ortalaması, CPU):**
  - **Öncesi:** `mean=0.0386s`, `status=ok`, `kps=913`, `matches=92`, `bboxes=[(48.6, 60.88, 209.51, 215.01), (378.6, 230.88, 539.51, 385.01)]`
  - **Sonrası:** `mean=0.0392s`, `status=ok`, `kps=913`, `matches=92`, `bboxes=[(48.6, 60.88, 209.51, 215.01), (378.6, 230.88, 539.51, 385.01)]`
  - Çıktılar birebir aynıdır; süre farkı ölçüm gürültüsü dahilindedir (performans artışı iddia edilmez).

---

## 2. Test, Regresyon ve Kod Kapsamı Sonuçları

- **`.venv\Scripts\python.exe -m pip check`:** `No broken requirements found.` (Exit 0)
- **`.venv\Scripts\python.exe scripts/verify_release.py`:** `STATUS: PASS` (`Missing: 0`, `Forbidden: 0`, `Missing pkgs: 0`, `App import: OK`)
- **Non-E2E Testler:** **128 passed, 0 failed, 0 skipped** (17.51s; `78` K1 + `50` K2)
- **Selenium E2E Testleri:** **7 passed, 0 failed, 0 skipped** (6.56s)
- **Toplam Regresyon:** **135 / 135 PASSED** (`85` K1 + `50` K2; sıfır regresyon)
- **Kod Kapsamı (Model doğruluğundan ayrıdır):**
  - **`backend/forgery`:** **%99.7** (`ai_detectors.py` **%100** [145/145], `classical_sift.py` **%100** [141/141], `image_loader.py` **%99** [76/77], `__init__.py` **%100**). Önceki %99'dan %99.7'ye yükselmesinin nedeni yeni anlamsız test eklenmesi değil, çift-kilit ve zaman bütçesi dallarının tek yardımcı fonksiyonda birleşmesiyle erişilemeyen tekrar satırlarının ortadan kalkmasıdır.
  - **Genel `backend`:** **%99** (`1339` ifade, `11` eksik, `coverage.xml` `line-rate="0.9918"`).

---

## 3. SonarQube Hazırlık Durumu (Gerçekleştirilen vs Gerçekleştirilmeyen)

- **Gerçekleştirilenler:**
  - `pytest --cov=backend --cov-report=xml` ile `coverage.xml` üretildi ve `xml.etree.ElementTree` ile geçerli XML (`line-rate=0.9918`) olduğu doğrulandı.
  - `git check-ignore -v coverage.xml` → `.gitignore:9:coverage.xml` ile Git takibi dışında olduğu doğrulandı.
  - Ortak [sonar-project.properties](../sonar-project.properties) incelendi (değiştirilmedi): `sonar.sources=backend,frontend`, `sonar.tests=tests`, `sonar.python.coverage.reportPaths=coverage.xml`, ağırlık/önbellek dışlamaları `backend/forgery` ile tam uyumlu.
- **Gerçekleştirilmeyenler:**
  - Canlı SonarQube sunucusu üzerinde gerçek `sonar-scanner` çalıştırılmamıştır.
- **Son Entegrasyon Sorumlusu İçin Gerçek SonarQube Çalıştırma Komutları:**
  ```powershell
  .venv\Scripts\python.exe -m pytest --ignore=tests/e2e/test_selenium_ui.py --cov=backend --cov-report=xml
  sonar-scanner -Dsonar.host.url=<SONAR_URL> -Dsonar.token=<SONAR_TOKEN>
  ```

---

## 4. Açık Riskler ve Son Entegrasyon Sorumlusuna Bırakılan Görevler

- **Model Riski (Korunuyor):** `convnext_ai_detector` pilot değerlendirmesinde zayıf genelleme (`Accuracy %57.5`, belirsiz `%47.5`, 0.5× resize `%40.0`) göstermiştir; CNN modeli Faz 6'da değiştirilmemiş, açık risk olarak korunmuştur.
- **Son Ortak Entegrasyona Bırakılanlar:** `backend/forgery/__init__.py` otomatik factory ihracı, K1'in 4 mock testinin güncellenmesi, `requirements.txt` birleştirmesi (`opencv-python-headless==5.1.0.95`, `torch==2.15.0+cpu`, `transformers==5.27.1`, `safetensors==0.8.0`), K3 ile OpenCV/PyTorch sürüm birliği, canlı SonarQube taraması ve `D01–D12` ortak ekip onayları.
