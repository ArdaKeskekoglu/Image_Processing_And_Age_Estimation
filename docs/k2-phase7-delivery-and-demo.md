# K2 – Faz 7 Nihai Teslim, Algoritma Karşılaştırması, Demo ve Entegrasyon Kılavuzu (`P7-K2`)

> **Durum Ayrımı (Şeffaflık İlkesi):**
> - **K2 Bireysel Geliştirme (Faz 0–7, `feature/forgery`):** Tamamlandı (SIFT klasik copy-move servisi, 2 bağımsız çevrimdışı AI modeli, 80 görüntülük MIT pilot değerlendirmesi, White-Box & STD testleri, AST refactoring, offline demo betiği).
> - **Ortak Sistem Entegrasyonu:** Ekip kararı gereği son entegrasyon sorumlusuna bırakılmıştır; otomatik factory ihracı, K1 mock test güncellemeleri, ortak `requirements.txt` birleştirmesi, canlı SonarQube taraması ve üç üyenin ortak onayları (`D01–D12`) henüz tamamlanmamıştır.

---

## Bölüm I — Algoritma Karşılaştırması ve Sunum Dokümantasyonu (Aşama C)

### 1. K2 Sorumluluk Alanı ve US-02 / US-03 Gereksinimleri
- **US-02 (10 puan):** Klasik özellik eşleştirme (SIFT / ORB / AKAZE) ile aynı görüntü içi kopyala-yapıştır (copy-move) sahtecilik analizi; algoritma adı, eşleşme kanıtı, şüpheli bölge koordinatları (`bbox`) ve yetersiz özellikte belirsiz (`uncertain`) durumu.
- **US-03 (10 puan):** En az iki bağımsız yapay zekâ algoritması (1 CNN + 1 Vision Transformer) ile ayrı skor/etiket üretimi, model bazlı kapsam/eşik/lisans raporu ve bir model hata verdiğinde diğerinin korunması (hata izolasyonu).

### 2. K2 Modülünün Teknik Mimarisi
- `backend/forgery/image_loader.py`: Bellek içi (diske yazmadan) Pillow RGB/gri çözümleme, GIF ilk kare (`seek(0)`) politikası, `ImageInfo` boyut doğrulaması, 20 MP görüntüler için kontrollü ölçekleme (`max_analysis_dim=1600`) ve orijinal piksel uzayına `bbox` geri dönüşümü.
- `backend/forgery/classical_sift.py`: `ClassicalForgeryAnalyzer` Strategy protokolünü uygulayan `SiftCopyMoveAnalyzer` ve `create_classical_analyzer()` factory fonksiyonu.
- `backend/forgery/ai_detectors.py`: `AIForgeryAnalyzer` Strategy protokolünü uygulayan thread-safe, çevrimdışı `HuggingFaceAIForgeryAnalyzer` (ConvNeXt CNN + NYUAD ViT) ve `create_ai_analyzers()` factory fonksiyonu.
- `backend/forgery/__init__.py`: Üst düzeyde ağır CV/ML import yapmayan paket tanımı (otomatik keşif son ortak entegrasyona kadar kapalı tutulur).

### 3. SIFT Algoritmasının Çalışma Mantığı
1. Kontrollü ölçeklenmiş gri görüntüde `cv2.SIFT_create(nfeatures=4000)` ile 128-boyutlu ölçek ve döndürme değişmez özellik noktaları çıkarılır (`kp_count < 25` ise `ModuleStatus.UNCERTAIN`).
2. `cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc, desc, k=4)` ile kendi kendine eşleştirme yapılır; kendisiyle eşleşme (`trainIdx == q_idx`) ve fiziksel olarak yakın komşular (`min_spatial_dist`) elenir.
3. **Lowe Ratio Testi (`0.75`):** En iyi eşleşme ikinci en iyi eşleşmeden yeterince ayrışmıyorsa reddedilir (bu adım düzenli tekrarlayan doğal dokulardaki yanlış pozitifleri bastırır).
4. **İteratif Afın RANSAC (`cv2.estimateAffinePartial2D`):** En fazla 3 bağımsız kopya çifti için öteleme, döndürme ve izotropik ölçek değişimlerine tutarlı inlier kümeleri çıkarılır; kaynak ve hedef `bbox` orijinal piksel koordinatlarına geri dönüştürülür.

### 4. SIFT, ORB, AKAZE ve SURF Karşılaştırması
> **Metodoloji Notu:** Bu projede yalnızca **SIFT** fiilen uygulanmış ve ölçülmüştür (**deneysel sonuçlar**). ORB, AKAZE ve SURF bilgileri literatür ve OpenCV dokümantasyonuna dayanan **teorik karşılaştırmadır** (deneysel ölçüm değildir).

| Algoritma | Değerlendirme Türü | Lisans / OpenCV Durumu | Ölçek & Döndürme | Copy-Move Uygunluğu | Sınırlılıklar |
|---|---|---|---|---|---|
| **SIFT (Seçilen)** | **Deneysel (Uygulandı)** | Apache-2.0 (`opencv-python-headless==5.1.0.95`, patent 2020'de doldu) | Yüksek (30° döndürme, 1.25× ölçek, 1.18× parlaklık, çoklu bölge test edildi) | Yüksek; 20 MP görüntüde CPU `0.417s`, `11.7 MB` tepe bellek | Düz/düşük dokulu görüntülerde `uncertain`; splicing/AI-üretimi tespit etmez |
| **ORB** | Teorik | Apache-2.0 (standart OpenCV) | Döndürmeye dayanıklı, ölçekte SIFT'ten zayıf | Orta (hızlı fakat ikili tanımlayıcılar parlaklık/sıkıştırmada daha kırılgan) | Ölçeklenmiş copy-move'da yüksek yanlış negatif riski |
| **AKAZE** | Teorik | Apache-2.0 (standart OpenCV) | Yüksek | Yüksek (doğrusal olmayan ölçek uzayı) | Düşük dokulu bölgelerde az keypoint |
| **SURF** | Teorik (Elendi) | Patent kısıtlı (`opencv-contrib` nonfree) | Yüksek | Yüksek | Açık kaynak lisans ve dağıtım uyumsuzluğu nedeniyle elendi |

### 5. SIFT Seçiminin Gerekçeleri
- Patentinin dolmuş olması ve standart `opencv-python-headless` içinde ek `contrib` gerekmeden çalışması.
- Döndürülmüş, ölçeklendirilmiş ve parlaklığı değiştirilmiş kopya bölgelerde en kararlı tanımlayıcıyı sunması.
- Kontrollü ölçekleme (`max_analysis_dim=1600`) ile 20 MP görüntülerde bile 0.5 saniyenin altında çalışarak 30 sn modül timeout sınırını geniş payla karşılaması.

### 6. ConvNeXT CNN Modelinin Çalışma Mantığı (`convnext_ai_detector`)
- `facebook/convnext-tiny-224` tabanlı saf modern Convolutional Neural Network (`ConvNextForImageClassification`, `depths=[3,3,9,3]`, `hidden_sizes=[96,192,384,768]`).
- `ConvNextImageProcessorPil` ile `shortest_edge=224`, RGB, ImageNet normalizasyonu uygulanır; yerel uzamsal konvolüsyon filtreleriyle doku/kenar/frekans kalıplarını sınıflandırır (`id2label: {0: 'FAKE', 1: 'REAL'}` → `score = P(FAKE)`).

### 7. Vision Transformer Modelinin Çalışma Mantığı (`vit_nyuad_ai_detector`)
- `ViTForImageClassification` (224×224 girdiyi sabit boyutlu yamalara [patch] böler, öz-dikkat [self-attention] katmanlarıyla görüntünün global bağlamını ve diffusion/jeneratör izlerini modeller).
- `ViTImageProcessorPil` ile `224×224`, mean/std `[0.5, 0.5, 0.5]` normalizasyonu uygulanır (`id2label: {0: 'dalle', 1: 'real', 2: 'sd'}` → `score = 1.0 - P(real) = P(dalle) + P(sd)`).

### 8. İki Bağımsız AI Modelinin Tercih Edilme Gerekçeleri
- Biri **yerel konvolüsyon (CNN)** diğeri **global öz-dikkat (ViT)** olmak üzere mimari olarak tamamen bağımsız iki aile seçilmiştir.
- Farklı ağırlık kaynakları, farklı ön işleme normalizasyonları ve farklı hata profilleri sayesinde tek bir modelin yanlılığı tüm US-03 çıktısını belirlemez; skorlar asla tek bir birleşik skora dönüştürülmez.

### 9. Model Kaynakları, Revision Bilgileri ve Lisansları
| Model | Repo ID | Sabit Revision (`sha`) | Lisans | Ağırlık Dosyası & Boyut |
|---|---|---|---|---|
| **Model A (CNN)** | `mmanikanta/ConvNeXT_AI_image_detector` | `bb63f4c062bd572ed50dcc2a28f1d67e8b8d8511` | `apache-2.0` | `pytorch_model.bin` (`106.19 MB`, `weights_only=True` doğrulandı) |
| **Model B (ViT)** | `NYUAD-ComNets/NYUAD_AI-generated_images_detector` | `b0a2e665f6e40164436cae6c0c95e7e4386f7684` | `apache-2.0` | `model.safetensors` (`327.33 MB`, AlDahoul & Zaki 2024) |

### 10–11. 80 Görüntülük Pilot Değerlendirme Yöntemi ve Ayrık Grup Tasarımı
- **Veri Seti (Repo Dışı):** `Parveshiiii/AI-vs-Real` (`sha: bce7ac5b95c36c5013389341b94c75aa44882165`, **MIT** lisansı, 80 görüntü / `7.95 MB`, `C:\Users\keske\.cache\k2_eval_dataset\`).
- **Ayrık Bölünme & Benzerlik Kontrolü:** Sabit `seed=2026`; SHA-256 + 8×8 dHash filtresi (`near_dups_skipped=1`, kalibrasyon-test arası minimum dHash Hamming mesafesi `6`). **40 Kalibrasyon** (20 AI + 20 Gerçek) yalnızca eşik taraması için; **40 Ayrı Nihai Test** (20 AI + 20 Gerçek) yalnızca tarafsız ölçüm ve dayanıklılık testleri için kullanıldı.
- **Genelleme Uyarısı:** 80 görüntülük bu çalışma bir **pilot değerlendirmedir**; genel model doğruluğunun kesin kanıtı olarak sunulmaz.

### 12–13. Pilot Metrikler, Belirsiz Sonuçların Ele Alınışı ve JPEG/Resize Dayanıklılığı
- **Belirsiz Sonuçların Metriklerde Ele Alınışı:** `eval_results.json` hesaplamasında her görüntü önce ikili karar eşiğine (`score >= threshold → AI`, aksi `Real`) göre Confusion Matrix (`TP, FP, TN, FN`), Accuracy, Precision, Recall ve F1-score hesabına **dahil edilmiştir**; buna paralel olarak `[low_band, high_band]` belirsizlik bandına düşen örnek sayısı (`uncertain_count` / `uncertain_rate`) **gizlenmeden ayrı bir sütun olarak** raporlanmıştır.

| Model (40 Ayrı Nihai Test Görüntüsü) | Eşik (Belirsiz Bant) | TP / FP / TN / FN | Accuracy | Precision | Recall | F1-score | Belirsiz Oranı | JPEG Q=70 F1 (`|Δ|`) | 0.5× Resize F1 (`|Δ|`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`vit_nyuad_ai_detector`** | `0.50` (`0.35–0.65`) | `17 / 7 / 13 / 3` | **75.0%** | **70.83%** | **85.0%** | **77.27%** | `5.0%` | **77.27%** (`0.0039`) | **77.27%** (`0.0194`) |
| **`convnext_ai_detector`** *(varsayılan)* | `0.50` (`0.35–0.65`) | `10 / 7 / 13 / 10` | **57.5%** | **58.82%** | **50.0%** | **54.05%** | **`47.5%`** | — | — |
| **`convnext_ai_detector`** *(kalibre)* | `0.45` (`0.30–0.60`) | `10 / 9 / 11 / 10` | **52.5%** | **52.63%** | **50.0%** | **51.28%** | **`47.5%`** | **52.63%** (`0.0163`) | **42.86%** (`0.0569`) |

- **Dürüst Risk Değerlendirmesi:** `convnext_ai_detector` eğitim veri seti belirsizliği (`unknown dataset`) nedeniyle dağılım dışı `1024×1024` AI görsellerinde ve 0.5× yeniden boyutlandırmada (`Accuracy %40.0`) zayıf genelleme göstermiştir. Bu düşük pilot performans gizlenmemekte ve açık risk olarak korunmaktadır.

### 14. CPU Performans Ölçümleri (`Python 3.13.0`, CPU-only, 30 sn Timeout Uyumlu)
- **SIFT (`max_analysis_dim=1600`):** 0.3 MP → `0.077s` (`2.9 MB`), 12 MP → `0.301s` (`11.0 MB`), 20 MP → `0.417s` (`11.7 MB`).
- **`convnext_ai_detector`:** soğuk yükleme `10.681s` (ilk `torch`/`transformers` import dahil; sıcak import `0.209s`), ort. sıcak çıkarım `0.067s`, 4 eşzamanlı istek toplam `0.253s` (`load_count==1`).
- **`vit_nyuad_ai_detector`:** soğuk yükleme `0.615s`, ort. sıcak çıkarım `0.218s`, 4 eşzamanlı istek toplam `0.741s` (`load_count==1`).

### 15–16. White-Box, STD, Refactoring ve Kod Kalitesi Sonuçları
- **Testler:** `50` K2 testi + `2` demo testi = `52` K2 testi (`85` K1 regresyonu korunuyor; toplam `137` test). Mock/izole birim testleri ile gerçek çevrimdışı CPU model testleri ayrı tutulur.
- **Refactoring (Faz 6):** `classical_sift.py::analyze` `220→134` satır (`CC 25→11`), `_filter_non_self_matches` `CC 14→6`, `ai_detectors.py` 3× hata bloğu duplikasyonu sıfırlandı (`_build_failure_result`), `image_loader.py` `CC 17→11`. Deterministik SIFT çıktısı birebir korundu.
- **Kod Kapsamı (Model doğruluğundan ayrıdır):** `backend/forgery` **%99.7**, genel `backend` **%99** (`coverage.xml` geçerli, `.gitignore` kapsamında takip dışı). **Canlı SonarQube sunucu taraması henüz yapılmamıştır.**

### 17. Model Sınırlılıkları ve Belirsizlik Politikası
- SIFT yalnızca copy-move hedefler; splicing, yeniden sıkıştırma veya üretken AI görsellerini yakalayamaz.
- AI modelleri dağılım dışı yeni jeneratörlerde, yoğun sıkıştırma/yeniden boyutlandırmada ve ekran görüntülerinde yanılabilir.
- Hiçbir çıktı kesin gerçeklik veya kesin sahtecilik kanıtı değildir; belirsiz bant (`uncertain`) ve açıklayıcı `score_meaning` her yanıtta zorunludur.

### 18. Demo Senaryoları ve Çalıştırma Komutu
```powershell
.venv\Scripts\python.exe scripts/k2_demo_runner.py
```
Çevrimdışı gerçek çalıştırma (`HF_HUB_OFFLINE=1`, toplam `7.119s`):
- SIFT temel copy-move (`74` inlier, `2` bölge), 30° döndürme (`63` inlier, `2` bölge), 1.25× ölçekleme (`97` inlier, `2` bölge), çoklu bölge (`202` inlier, `4` bölge), temiz kontrol (`0` bulgu), düz doku (`uncertain`).
- İki bağımsız AI modeli (prosedürel grafik açıkça `procedural_synthetic_graphic_not_generative_ai` olarak işaretlenir; repo dışı MIT pilot önbelleği varsa 1 gerçek + 1 AI örnek ayrıca gösterilir).
- Kısmi AI hata izolasyonu (Model A `error` iken Model B, SIFT ve K1 metadata `ok`) ve boş önbellekte ağırlık yokken kontrollü `unavailable` (`score=None, label=None`).

---

## Bölüm II — Son Entegrasyon Sorumlusuna Nihai Teslim Kontrol Listesi (Aşama D)

| # | Konu | Kesin Bilgi / Yapılacak İşlem |
|---|---|---|
| 1 | **K2 Kaynak Kodları** | `backend/forgery/__init__.py`, `image_loader.py`, `classical_sift.py`, `ai_detectors.py` |
| 2 | **K2 Test & Demo Dosyaları** | `tests/unit/test_forgery_classical_prototype.py`, `test_forgery_classical_service.py`, `test_forgery_ai_detectors.py`, `test_whitebox_k2_branches.py`, `test_k2_demo_runner.py`; `tests/api/test_k2_classical_integration.py`, `test_k2_ai_integration.py`, `test_k2_std_suite.py`; `scripts/k2_demo_runner.py` |
| 3 | **GitHub Branch** | `feature/forgery` (`origin/feature/forgery`) |
| 4 | **Python Sürümü** | `Python 3.13.0` (izole `.venv`, `pyproject.toml: requires-python >= 3.11`) |
| 5 | **Kesin K2 Bağımlılıkları** | `opencv-python-headless==5.1.0.95`, `torch==2.15.0+cpu` (`--extra-index-url https://download.pytorch.org/whl/cpu`), `transformers==5.27.1`, `safetensors==0.8.0`, `huggingface-hub==2.7.0` |
| 6 | **OpenCV Çakışma Riski** | `opencv-python` (GUI) ile `opencv-python-headless` aynı `.venv`'de çakışabilir; K3 ile birlikte tek OpenCV paketi (tercihen `opencv-python-headless`) sabitlenmelidir. |
| 7 | **PyTorch / torchvision Uyumu** | K2 için `torchvision` gerekmez (`ConvNextImageProcessorPil` / `ViTImageProcessorPil`). K3 `torchvision` isterse `torch==2.15.0+cpu` ile aynı CPU indeksinden eşleşen sürüm kurulmalıdır. |
| 8 | **Güvenli Model Hazırlama** | Repo içine ağırlık konulmaz (`verify_release.py` yasaklar). Tek seferlik `snapshot_download` komutu (bkz. `docs/k2-phase5-std-and-whitebox-report.md` §2.3) ile `weights_only=True` ve `trust_remote_code=False` uyumlu indirilir. |
| 9 | **Model Cache & Ortam Değişkenleri** | Varsayılan `~/.cache/huggingface/hub`; özel dizin için `K2_MODEL_CACHE_DIR`; tam çevrimdışı için `HF_HUB_OFFLINE=1`. |
| 10 | **Sabit Revision Değerleri** | ConvNeXt: `bb63f4c062bd572ed50dcc2a28f1d67e8b8d8511`; NYUAD ViT: `b0a2e665f6e40164436cae6c0c95e7e4386f7684`. |
| 11 | **CPU Varsayılan Politikası** | CPU varsayılan zorunlu çalışma (tüm testler CPU'da geçti); GPU yalnızca opsiyonel hızlandırmadır. |
| 12 | **Çevrimdışı Çalışma** | `local_files_only=True` ve `trust_remote_code=False` kod içinde sabit; ağırlık yoksa `status="unavailable"` döner. |
| 13 | **Preload Uyumluluğu (K1 Değerlendirmesi)** | Mevcut K1 `ServiceRegistry.build()` başlangıçta `create_ai_analyzers()` çağırır. K2 `create_ai_analyzers(preload=False)` varsayılanı lazy-load'dur (soğuk ilk istek `~10.7s` < 30s timeout). K1 entegrasyon dalında startup preload istenirse `create_ai_analyzers(preload=True)` veya ortam değişkeni (`K2_PRELOAD_AI_MODELS=1`) ile uyumludur; **birleşik sunucuda canlı preload davranışı henüz test edilmemiştir** (entegrasyonda doğrulanmalıdır). |
| 14 | **Factory Fonksiyonlarını Etkinleştirme** | Son entegrasyonda `backend/forgery/__init__.py` içine lazy-import sarmalayıcılı `create_classical_analyzer()` ve `create_ai_analyzers()` eklenir (bkz. `docs/k2-phase5-std-and-whitebox-report.md` §2.1). |
| 15 | **ServiceRegistry Entegrasyonu** | Factory'ler ihraç edilince `ServiceRegistry.build()` K2'yi otomatik `"real"` olarak keşfeder; `backend/app/` değişikliği gerekmez. |
| 16 | **K1 Mock Test Güncellemeleri** | Factory ihracı açılmadan önce 3 K1 testi (`test_registry.py:48–57`, `test_integration_scenarios.py:39–52`, `test_analysis_service.py:35–54`) ve K3 bağlanınca `test_endpoints.py:73` izole `module_importer` kullanacak şekilde güncellenmelidir. |
| 17 | **K3 Uyumluluğu** | `origin/feature/k3-person-age` (`89ed770`) yalnızca `backend/person_age/`, `tests/person_age/` ve `docs/progress/K3.md` içerir — dosya çakışması yoktur; yalnızca OpenCV/PyTorch paket sürümleri ortak `requirements.txt`'te birleştirilmelidir. |
| 18 | **Gerçek API & Frontend E2E Testi** | K1+K2+K3 birleşimi sonrası `POST /api/analyze` ve `tests/e2e/test_selenium_ui.py` üzerinde tüm 6 US'nin gerçek çıktıları (SIFT `<canvas>` kutuları + 2 AI kartı + K3 kişi/yaş kutuları) doğrulanmalıdır. |
| 19 | **Ortak SonarQube Analizi** | `pytest --ignore=tests/e2e/test_selenium_ui.py --cov=backend --cov-report=xml` ardından `sonar-scanner` çalıştırılıp kalite kapısı ekran çıktısı alınmalıdır. |
| 20 | **Son Sistem Doğrulama Komutları** | `pip check`, `python scripts/verify_release.py`, `python scripts/k2_demo_runner.py`, `pytest --cov=backend --cov-report=xml`, `pytest tests/e2e/test_selenium_ui.py`. |
| 21 | **Bilinen Teknik Riskler & Çözümler** | (a) `convnext_ai_detector` zayıf pilot genelleme (`Accuracy %57.5`, belirsiz `%47.5`) → Strategy arayüzüyle eğitim verisi belgelenmiş CNN ile değiştirilebilir; (b) soğuk ilk istek `~10.7s` → canlı demoda `preload=True` önerilir; (c) K1 mock test kırılması → madde 16. |
