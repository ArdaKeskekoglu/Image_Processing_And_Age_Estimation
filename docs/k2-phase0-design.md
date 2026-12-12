# K2 – Faz 0 Tasarım, Algoritma/Model Seçimi ve Entegrasyon Planı (`P0-K2`)

> **Amaç:** [AGENTS.md](../AGENTS.md) gereği ortak proje belgeleri (`02-ekip-ve-sartname.md`, `03-teknik-mimari.md`, `07-kararlar.md`, `10-api-sozlesmesi.md`, `requirements.txt`) ekip onayı ile güncellenir. Bu belge, K2'nin (`US-02` klasik sahtecilik, `US-03` iki bağımsız AI modeli) Faz 0 (`P0-K2`) araştırma, doğrulama, entegrasyon sözleşmesi ve Faz 1 uygulama planını kayıt altına alır.
>
> **Kapsam Notu:** Bu aşamada K2 uygulama kodu yazılmamış, ML bağımlılıkları kurulmamış ve model ağırlıkları indirilmemiştir.

---

## 1. Başlangıç Durumu ve Çalışma Ortamı

- **Aktif Dal:** `feature/forgery` (`origin/main` üzerinden oluşturuldu)
- **Başlangıç Commit Kimliği:** `1751fe968d6e0d11881fd1a49c4486eb0a4729c9` (`Merge pull request #1 from ArdaKeskekoglu/yuarda-branch`)
- **Python Sürümü & Sanal Ortam:** `Python 3.13.0`, izole proje sanal ortamı `.venv/` (`.gitignore:3` ile Git takibi dışında doğrulandı)
- **Donanım:** `NVIDIA GeForce RTX 4050 Laptop GPU` (6141 MiB VRAM) mevcut; ancak ekip taşınabilirliği için **CPU varsayılan**, GPU opsiyonel hızlandırma olarak tasarlanır.
- **K1 Bağımlılıkları:** `requirements.txt` (10 paket) Python 3.13.0 `.venv` ortamına tam belirtilen sürümleriyle sorunsuz kuruldu (`python -m pip check` → `No broken requirements found.`).

---

## 2. K1 Başlangıç Regresyon Sonuçları (K2 Öncesi Temel Ölçüm)

K1 kaynak kodlarında veya testlerinde hiçbir değişiklik yapılmadan `.venv\Scripts\python.exe` ile çalıştırılan doğrulamalar:

| Kontrol / Komut | Gerçek Sonuç | Süre | Not |
|---|---|---|---|
| `.venv\Scripts\python.exe -m pip check` | `No broken requirements found.` (Exit 0) | <1s | Bağımlılık çakışması yok |
| `.venv\Scripts\python.exe scripts/verify_release.py` | `STATUS: PASS` (`Missing files: 0`, `Forbidden: 0`, `Missing pkgs: 0`, `App import: OK`) | <1s | Hijyen ve paketleme geçti |
| `.venv\Scripts\python.exe -m pytest -v --ignore=tests/e2e/test_selenium_ui.py --cov=backend --cov-report=term-missing` | **78 passed, 0 failed, 0 skipped** (1 `StarletteDeprecationWarning`) | 2.39s | `backend` kapsamı: **%99** (`976` ifade, `10` eksik) |
| `.venv\Scripts\python.exe -m pytest -v tests/e2e/test_selenium_ui.py` | **7 passed, 0 failed, 0 skipped** | 28.10s | Gerçek Headless Chrome E2E |
| **Toplam Başlangıç Regresyonu** | **85 / 85 PASSED (0 failed, 0 skipped, 0 çalıştırılamayan)** | — | K1'in raporladığı 85 test ve %99 kapsam birebir doğrulandı |

> **Ortam Notu:** `TestClient` ve Selenium E2E testleri yerel soket/Chrome başlattığı için kısıtlı sandbox yerine standart yerel çalışma ortamında çalıştırıldı.

---

## 3. Klasik Görüntü Sahteciliği Algoritması Seçimi (US-02 / `D05`)

### 3.1. SIFT, ORB ve AKAZE Karşılaştırması

| Ölçüt | **SIFT (Birincil Seçim)** | ORB (Alternatif) | AKAZE (Alternatif) |
|---|---|---|---|
| **Copy-move uygunluğu** | Çok yüksek; yoğun ve ayırt edici 128-boyutlu float tanımlayıcılar | Orta; ikili (binary) tanımlayıcılar parlaklık/yeniden sıkıştırmada daha kırılgan | Yüksek; doğrusal olmayan ölçek uzayında gürbüz |
| **Ölçek & döndürme dayanıklılığı** | Ölçek ve döndürme değişmezliği en yüksek | Döndürmeye dayanıklı, ölçek değişimlerinde SIFT'ten zayıf | Ölçek ve döndürmeye dayanıklı |
| **Yanlış pozitif / negatif riski** | Tekrarlayan doğal desenlerde (tuğla, çit, yaprak) yanlış pozitif riski → Lowe ratio testi + minimum uzamsal mesafe + RANSAC/DBSCAN geometrik filtre ile azaltılır | Düşük doku ve yeniden ölçeklenmiş kopyalarda daha yüksek yanlış negatif | Çok düz/bulanık görüntülerde az keypoint → yanlış negatif (`uncertain`) |
| **Tekrarlayan doğal desen etkisi** | Yüksek benzerlikli doğal dokular sahte küme üretebilir; geometrik tutarlılık (homografi/afin inlier eşiği) ve belirsizlik mesajı zorunludur | Benzer risk; daha gürültülü eşleşmeler | Benzer risk; SIFT'e yakın davranış |
| **CPU performansı & bellek** | Orta (20 MP görüntüde doğrudan çalıştırılırsa 30s sınırına yaklaşabilir → analiz için en uzun kenar üst sınırı, ör. `max_dim=1600` ile ölçekleyip `bbox`'ı orijinal piksel uzayına geri eşleme ile CPU'da <2 sn hedefi) | Çok hızlı (ms düzeyinde), en düşük bellek | SIFT'ten biraz daha hızlı/benzer, orta bellek |
| **OpenCV sürümü & lisans** | Standart `opencv-python-headless` (>=4.4) içinde; **patenti 2020'de doldu**, OpenCV **Apache-2.0** lisansı | Standart `opencv-python-headless`, **Apache-2.0** (patentsiz) | Standart `opencv-python-headless`, **Apache-2.0** (patentsiz) |
| **30 sn timeout & ≤20 MP desteği** | Analiz öncesi kontrollü küçültme (`scale_x`, `scale_y`) + `nfeatures` üst sınırı (ör. `4000`) ile 20 MP görüntülerde bile bellek ve 30 sn sınırı güvende | Çok rahat | Kontrollü küçültme ile rahat |
| **Orijinal koordinat `bbox` üretimi** | Ölçeklenmiş uzayda bulunan küme kutuları `(x / scale_x, y / scale_y)` ile orijinal `[0..width, 0..height]` piksel uzayına kırpılarak (`clamp`) dönüştürülür | Aynı | Aynı |

*(Not: `01-gereksinimler.md` içinde adı geçen **SURF**, OpenCV'de patentli `nonfree` modülünde yer aldığı ve `opencv-contrib-python` gerektirdiği için **elenmiştir**.)*

### 3.2. Kesin Karar (`D05` Önerisi)
- **Birincil algoritma:** **SIFT** (`cv2.SIFT_create`).
- **Tek algoritma odağı:** Faz 1–2'de yalnızca SIFT tabanlı copy-move boru hattı geliştirilecektir. ORB ve AKAZE yalnızca ileride performans/karşılaştırma ihtiyacı doğarsa Strategy arayüzü üzerinden eklenecek alternatifler olarak belgelenmiştir.
- **Kapsam sınırı:** SIFT copy-move analizi **yalnızca aynı görüntü içi kopyalanmış bölgeleri** tespit etmeye yöneliktir; farklı görüntüden yapıştırma (splicing) veya tamamen AI ile üretilmiş görselleri tespit edemez. Yetersiz keypoint (< minimum eşik) durumunda `ModuleStatus.UNCERTAIN` döndürülür.

---

## 4. İki Bağımsız AI Modelinin Kesin Seçimi (US-03 / `D06`)

Her modelin gerçek mimarisi, `sha` (revision), lisans, `id2label`, ön işleme (`preprocessor_config.json`) ve ağırlık boyutu Hugging Face resmi API ve `config.json` / `README.md` dosyalarından **doğrudan doğrulanmıştır** (ağırlık indirilmemiştir).

### 4.1. Birincil Öneri: 1 CNN + 1 Vision Transformer (Mimari Olarak Bağımsız İkili)

| Özellik | **Model A — CNN (Birincil)** | **Model B — Vision Transformer (Birincil)** |
|---|---|---|
| **Tam Model Kimliği** | `mmanikanta/ConvNeXT_AI_image_detector` | `NYUAD-ComNets/NYUAD_AI-generated_images_detector` |
| **Kaynak Bağlantısı** | `https://huggingface.co/mmanikanta/ConvNeXT_AI_image_detector` | `https://huggingface.co/NYUAD-ComNets/NYUAD_AI-generated_images_detector` |
| **Sabitlenen Revision (`sha`)** | `bb63f4c062bd572ed50dcc2a28f1d67e8b8d8511` | `b0a2e665f6e40164436cae6c0c95e7e4386f7684` |
| **Doğrulanan Gerçek Mimari (`config.json`)** | `ConvNextForImageClassification` (`model_type: "convnext"`, taban: `facebook/convnext-tiny-224`, `hidden_sizes: [96, 192, 384, 768]`, `depths: [3, 3, 9, 3]`) — **Saf Modern CNN** | `ViTForImageClassification` (`model_type: "vit"`, `image_size: 224`) — **Vision Transformer** |
| **Lisans (Kod & Ağırlık)** | `apache-2.0` (taban model `facebook/convnext-tiny-224` da Apache-2.0) | `apache-2.0` |
| **Eğitim Veri Seti & Akademik Kaynak** | Model kartı Hugging Face Trainer ile otomatik üretilmiş; **veri seti adı açıkça belirtilmemiş** (`unknown dataset`, val accuracy `0.9826`, val loss `0.0518`). *Açık risk olarak kayıtlı; Faz 4'te kendi kontrollü verimizle doğrulanacak.* | Akademik çalışma: **AlDahoul & Zaki (2024)**, NYU Abu Dhabi Communication Networks Lab (*"Detecting AI-Generated Images Using Vision Transformers"*, `imagefolder` gerçek vs DALL-E & Stable Diffusion; val accuracy `0.9736`, val loss `0.0987`). |
| **Sınıf Etiketleri (`id2label`)** | `{"0": "FAKE", "1": "REAL"}` | `{"0": "dalle", "1": "real", "2": "sd"}` |
| **Tespit Edebildiği Sahtecilik Türü** | AI-üretimi / sentetik görüntü tespiti | AI-üretimi görsel tespiti (DALL-E ve Stable Diffusion odaklı) |
| **Girdi Boyutu & Ön İşleme (`preprocessor_config.json`)** | `ConvNextImageProcessor`: `shortest_edge=224`, RGB, rescale, ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` | `ViTFeatureExtractor`: `224x224`, RGB, rescale, mean `[0.5, 0.5, 0.5]`, std `[0.5, 0.5, 0.5]` |
| **Çıktı Skorunun Anlamı (`0.0–1.0`)** | `score = P(FAKE)` — Model kapsamındaki sentetik/manipüle olasılık sinyali (kesin kanıt değildir) | `score = P(dalle) + P(sd) = 1.0 - P(real)` — DALL-E/SD üretimi olasılık sinyali (kesin kanıt değildir) |
| **Ağırlık Dosyası & Gerçek Boyutu** | `pytorch_model.bin` — **106.19 MB** | `model.safetensors` — **327.33 MB** |
| **Erişilebilirlik** | Açık (`gated: False`, `private: False`) | Açık (`gated: False`, `private: False`) |
| **CPU / GPU & Çevrimdışı Çalışma** | CPU zorunlu çalışma, CUDA GPU opsiyonel; yerel önbellekten `local_files_only=True` ile çevrimdışı | CPU zorunlu çalışma, CUDA GPU opsiyonel; yerel önbellekten `local_files_only=True` ile çevrimdışı |
| **Bilinen Sınırlılıklar** | Veri seti kaynağı belirsiz; yeni jeneratörlerde (Flux, Midjourney v6+) ve yoğun JPEG/ekran görüntüsü sıkıştırmasında doğruluk düşebilir; `pytorch_model.bin` (pickle) formatında olduğundan güvenilir sabit `sha` ile yüklenmelidir | Eğitim odağı DALL-E ve Stable Diffusion; klasik Photoshop splicing/copy-move veya yüz takası (deepfake) için tasarlanmamıştır; yeniden sıkıştırma performansı düşürebilir |

### 4.2. Doğrulanmış Yedek Adaylar (Gerektiğinde Değiştirilebilir)
- **Yedek CNN:** `mmanikanta/ResNet_AI_image_detector` (`ResNetForImageClassification`, `apache-2.0`, `sha: a11a1cea6ee684cd0c2b1bbb6e5b5cd04232f30e`, `pytorch_model.bin` **90.0 MB**, `FAKE/REAL`; benzer şekilde veri seti belirsiz).
- **Yedek ViT (Deepfake Odaklı):** `prithivMLmods/Deep-Fake-Detector-v2-Model` (`ViTForImageClassification`, `apache-2.0`, `sha: 3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093`, `model.safetensors` **327.32 MB**, `Realism/Deepfake`, 56.001 test örneği raporu: accuracy `%92.12`). Eğer ekip/hoca US-03'te AI-üretimi yanında **deepfake** kapsamasını önceliklendirirse Model B olarak bu model seçilebilir.
- **Yedek ViT (SigLIP):** `Ateeqq/ai-vs-human-image-detector` (`SiglipForImageClassification`, `apache-2.0`, `sha: 60e82406916921b823616bee33397baab38af3f0`, `model.safetensors` **354.35 MB**, 60K+60K veri; ancak model kartında kullanıcıların overfitting bildirdiği açıkça not edilmiştir).
- **Elenen Adaylar:** `Organika/sdxl-detector` (`cc-by-nc-3.0` ticari olmayan lisans kısıtı), `xRayon/convnext-ai-images-detector` (1.05 GB `.pth` ve standart `config.json` yok), `Fealtyy/deepfake-detector-efficientnet-b4` (`config.json` ve `preprocessor_config.json` yok).

### 4.3. US-03 Kapsam Ayrımı ve Belirsizlik Notu
- **AI-üretimi / deepfake tespiti** (US-03) ile **klasik yerel manipülasyon (copy-move)** (US-02) farklı problemlerdir.
- Seçilen iki AI modeli (CNN + ViT) bir görüntünün yapay zekâ tarafından üretilmiş/sentetik olup olmadığına dair **iki bağımsız mimariden ayrı sinyal** üretir; ancak klasik Photoshop copy-move veya kısmi splicing manipülasyonlarında güvenilir değildir (copy-move kapsamını US-02 / SIFT üstlenir).
- **Açık soru (Hocaya / Ekibe):** US-03 kapsamının "AI-üretimi görsel tespiti (CNN + ViT)" olarak kabul edilmesi veya ikinci modelin deepfake odaklı (`prithivMLmods/Deep-Fake-Detector-v2-Model`) seçilmesi Faz 0 kapanışında ekipçe onaylanmalıdır.

---

## 5. Bağımlılık, CPU/GPU ve Çevrimdışı Çalışma Planı (Henüz Kurulmadı)

`requirements.txt` ve `pyproject.toml` **ekip onayı olmadan değiştirilmeyecektir**. Faz 1–3 için önerilen ek K2 bağımlılıkları:

1. **Faz 1–2 (US-02 Klasik):**
   - `opencv-python-headless` (Python 3.13 wheel uyumlu, GUI bağımlılığı yok; `numpy==2.4.6` ile uyumluluğu Faz 1 kurulumunda doğrulanacak).
2. **Faz 3 (US-03 AI Modelleri):**
   - `torch` (CPU wheel varsayılan; GPU varsa opsiyonel CUDA build) + `transformers` + `safetensors` + `huggingface-hub`.
   - **Python 3.13 Uyumluluk Riski (`D08`):** `numpy==2.4.6` ve `Python 3.13.0` üzerinde `opencv-python-headless` ve `torch` wheel uyumluluğu Faz 1 ve Faz 3 kurulumlarından önce doğrulanacaktır. Eğer K2 veya K3 (YOLO/yüz/yaş) paketlerinde Python 3.13 wheel/ABI çakışması çıkarsa, ekip onayı ile **Python 3.12** sanal ortamına geçiş önerilecektir.
3. **Çevrimdışı Çalışma & Hijyen (`verify_release.py` uyumu):**
   - Repo içine **hiçbir `.pt`, `.pth`, `.bin`, `.onnx`, `.safetensors` dosyası konulmayacaktır** (`verify_release.py` bunu yasaklar).
   - Model ağırlıkları ayrı bir hazırlık komutuyla repo dışındaki önbelleğe (`K2_MODEL_CACHE_DIR` veya standart `~/.cache/huggingface/hub`) sabitlenmiş `revision=sha` ile indirilecek; çalışma zamanında `local_files_only=True` ile tamamen çevrimdışı yüklenecektir.
   - Ağırlık yerelde yoksa uygulama çökmez; ilgili AI modeli `ModuleStatus.UNAVAILABLE` (`score=None, label=None`) döner.

---

## 6. K1 Entegrasyon Sözleşmesi ve K3 Uyumluluğu

### 6.1. K1 Bağlayıcı Sözleşmesi (`backend/app/registry.py`, `backend/schemas/`)
- **`backend/forgery/__init__.py` Factory İmzaları:**
  - `create_classical_analyzer() -> ClassicalForgeryAnalyzer` (`algorithm_name: str`, `analyze(image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult`).
  - `create_ai_analyzers() -> Sequence[AIForgeryAnalyzer]` (en az 2 bağımsız nesne; her birinde `model_name: str` ve `analyze(image_bytes: bytes, image_info: ImageInfo) -> AIModelResult`).
- **Bağımlılık ve Hata İzolasyonu Tasarımı (K1 koduna dokunmadan):**
  - `backend/forgery/__init__.py` üst seviyede `cv2`, `torch` veya `transformers` **import etmeyecektir** (lazy import). Böylece örneğin `torch` eksik olsa bile `create_classical_analyzer()` (`cv2`) çalışmaya devam eder ve `_import_module_safe` tüm K2 paketini `error` durumuna düşürmez.
  - `create_ai_analyzers()` içinde her bir model kendi `try/except` bloğuyla başlatılır; Model A yüklenemezse kendi içinde `status=ModuleStatus.ERROR` (`score=None, label=None`, `error_detail=...`) dönen izole bir analizör nesnesi olarak listeye eklenir, Model B normal çalışmaya devam eder.
- **GIF İlk Kare & Orijinal Koordinat Politikası:**
  - `AnalysisService` ham baytları (`raw_bytes`) geçirir. K2 ortak görüntü yükleyicisi (`Pillow` ile `io.BytesIO(image_bytes)`) `GIF` için `img.seek(0)` + `convert("RGB")` uygular; tüm `ClassicalFinding.bbox` değerleri orijinal `(image_info.width, image_info.height)` sınırlarına kırpılır (`0 <= x1 < x2 <= width`, `0 <= y1 < y2 <= height`).
- **Eşzamanlılık, Tekrar Yüklemeyi Önleme ve 30 sn Timeout:**
  - `ServiceRegistry.build()` uygulama açılışında bir kez çalışır; analizör nesneleri singleton gibi tutulur.
  - Ağır AI ağırlıkları thread-safe `threading.Lock` altında tek seferlik yüklenir (isteğe bağlı lazy-init veya startup preload); çıkarım sırasında `torch.no_grad()` ve salt-okunur ağırlık kullanımıyla eşzamanlı `POST /api/analyze` istekleri güvenli çalışır.
  - 30 sn `module_timeout_seconds` sınırı `AnalysisService` tarafından her K2 analizörüne **ayrı ayrı** uygulanır.

### 6.2. K3 Uyumluluk Değerlendirmesi
- K3 (`backend/person_age/`) ileride YOLO (`ultralytics`), yüz dedektörü ve yaş modeli ekleyeceğinde `torch`, `numpy`, `opencv-python-headless` sürümlerinin ortak olması gerekir.
- K2, `opencv-python` (GUI) yerine `opencv-python-headless` önererek Linux/CI/headless ortam çakışmalarını önler; `torch` sürümü K3 ile ortak `D08` kararında sabitlenmelidir.
- K2 kendi testlerini `tests/unit/test_forgery_*.py` ve `tests/api/test_k2_*.py` altında tutarak K1/K3 test dosyalarıyla çakışmayı önler.

---

## 7. Mock Testleriyle İlgili Koordinasyon Planı (Kritik Entegrasyon Riski)

Mevcut K1 test paketinde **gerçek `backend.forgery` (ve ileride `backend.person_age`) repoda yok** varsayımına dayanan 4 test tespit edildi:

| Test Dosyası ve Fonksiyonu | Beklediği Mevcut Davranış | Ne Zaman ve Neden Kırılır? |
|---|---|---|
| `tests/unit/test_registry.py::test_default_registry_uses_real_k1_and_mock_k2_k3` (L48–57) | `ServiceRegistry.build()` sonrası `classical.mode == "mock"`, `ai_models.mode == "mock"`, `person_age.mode == "mock"` | **K2 (`backend/forgery`) eklenince hemen kırılır** (registry gerçek K2'yi keşfedip `"real"` döner). |
| `tests/api/test_integration_scenarios.py::test_get_modules_default_phase3_status` (L39–52) | `GET /api/modules` yanıtında `classical.mode == "mock"` ve `ai_models.mode == "mock"` | **K2 eklenince hemen kırılır**. |
| `tests/unit/test_analysis_service.py::test_default_service_runs_real_metadata_and_transparent_mocks` (L35–54) | `AnalysisService()` varsayılan çağrısında `classical.status == UNAVAILABLE` ve `ai_models` tümü `UNAVAILABLE` | **K2 eklenince hemen kırılır**. |
| `tests/api/test_endpoints.py::test_t01_valid_jpeg_upload_and_no_disk_persistence` (L73) | `any("mock" in w.lower() for w in parsed.warnings)` | K2 eklenince K3 hâlâ mock olduğundan geçer; **K3 de eklenince kırılır**. |

### Önerilen Ortak Test Değişikliği (K1 Sorumluluğunda / Faz 2–4 Entegrasyonu Öncesi)
- **K2 olarak K1 testlerini izinsiz değiştirmeyeceğiz.**
- **K1'e (Yusuf Arda) açılacak issue önerisi:**
  1. Mock fallback davranışını test eden testler (`test_default_registry_uses_real_k1_and_mock_k2_k3`, `test_default_service_runs_real_metadata_and_transparent_mocks`, `test_get_modules_default_phase3_status`) doğrudan çıplak `ServiceRegistry.build()` yerine **izole bir `module_importer` (her zaman `ModuleNotFoundError` fırlatan)** veya açık `Mock*Analyzer` enjeksiyonu ile mock davranışını test etmelidir.
  2. `test_t01_valid_jpeg_upload_and_no_disk_persistence` içinde mock uyarısı zorunluluğu kaldırılmalı veya yalnızca `has_mock_modules` durumunda beklenmelidir.
  3. Böylece hem K2 hem K3 gerçek modülleri eklendiğinde mock fallback testleri deterministik biçimde geçmeye devam eder; gerçek modül keşfi ise K2/K3'ün kendi entegrasyon testleriyle doğrulanır.

---

## 8. Skor ve Eşik Politikası (`D10`)

- Her AI modeli kendi eğitim kapsamı ve çıktı anlamı (`score_meaning`) ile **ayrı ayrı** değerlendirilir.
- İki modelin skorları **asla tek bir birleşik skorda toplanmaz**.
- İki model için aynı eşikler otomatik doğru kabul edilmez; `0.35 / 0.65` gibi 3 bantlı yapı yalnızca **Faz 0 başlangıç taslağıdır** ve doğrulanmış eşik olarak kullanılmaz.
- Model bazlı kesin eşikler, Faz 4'te kontrollü değerlendirme örnekleri (gerçek fotoğraflar + bilinen AI üretimi görseller) üzerinde yanlış pozitif / yanlış negatif oranları ölçülerek belirlenecektir.
- Tüm etiketler ve mesajlar belirsizlik içerir (`low_synthetic_signal`, `uncertain_signal`, `elevated_synthetic_signal`); hiçbir çıktı "kesin gerçek" veya "kesin sahte" hükmü vermez.

---

## 9. Açık Riskler ve Çözüm Önerileri

1. **Model A (`ConvNeXT_AI_image_detector`) veri seti belirsizliği:** Model kartında eğitim veri seti yazmadığı için Faz 4'te kontrollü test verisi üzerinde doğrulama yapılmalı; yetersiz kalırsa Strategy arayüzüyle yedek CNN (`ResNet_AI_image_detector` veya ekip onaylı başka bir CNN) ile kolayca değiştirilebilmelidir.
2. **Python 3.13 + `numpy==2.4.6` ML wheel uyumluluğu:** Faz 1'de `opencv-python-headless`, Faz 3'te `torch`/`transformers` kurulumu öncesinde uyumluluk kontrol edilecek; çakışma olursa ekip onayıyla Python 3.12'ye geçilecektir.
3. **K1 Mock Test Çakışması:** Yukarıdaki Bölüm 7'deki 3 K1 testi K2 eklendiğinde fail olacaktır; Faz 2 entegrasyonu öncesinde K1 ile koordine edilmelidir.
4. **SIFT'in doğal tekrarlayan dokularda yanlış pozitif riski:** Geometrik tutarlılık filtresi (RANSAC/DBSCAN) ve minimum küme eşiği + açık belirsizlik mesajı ile yönetilecektir.

---

## 10. Faz 1 (`P1-K2`) Ayrıntılı Uygulama Planı (Onay Bekliyor)

Faz 0 onaylandıktan sonra **Faz 1 (`P1-K2`: ORB/SIFT prototipi ve kontrollü kopyalama örnekleri)** için plan:
1. **Bağımlılık onayı:** `.venv` içine `opencv-python-headless` kurulumu ve Python 3.13 / `numpy==2.4.6` uyumluluğunun doğrulanması (ekip onayı olmadan `requirements.txt` değiştirilmez; öneri raporlanır).
2. **Oluşturulacak dosyalar:**
   - `backend/forgery/image_loader.py`: Ham baytlardan Pillow ile güvenli RGB yükleme, GIF ilk kare (`seek(0)`) politikası ve orijinal boyut/ölçekleme yardımcısı.
   - `backend/forgery/classical_sift.py`: SIFT keypoint çıkarımı, kNN + Lowe ratio testi, minimum uzamsal mesafe filtresi ve temel copy-move kümeleme prototipi (`ClassicalForgeryAnalyzer` protokolüne uyumlu taslak).
   - `tests/unit/test_forgery_classical_prototype.py`: Kodla üretilen deterministik sentetik dokulu copy-move örnekleri (pozitif kopya örneği, temiz kontrol örneği, düz/düşük dokulu `uncertain` örneği, GIF ilk kare örneği).
   - *(Not: K1'in 3 mock testini Faz 1'de erken kırmamak için `backend/forgery/__init__.py` içinde `create_classical_analyzer` ihracı Faz 2'de K1 koordinasyonu ile veya kullanıcı onayıyla etkinleştirilecektir.)*
3. **Faz 1 Kabul Kriterleri:**
   - Sentetik copy-move örneğinde şüpheli bölge `bbox` orijinal piksel uzayında tespit edilir; düz dokulu örnekte `uncertain` döner; K1'in mevcut 85 regresyon testi bozulmadan geçer.
