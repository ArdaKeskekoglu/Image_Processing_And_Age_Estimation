# K2 – Faz 5 White-Box, STD Raporu ve Son Entegrasyon Sorumlusu Teslim Kılavuzu (`P5-K2`)

> **Durum Ayrımı (Yeni Ekip Kararı):**
> - **K2 Yerel Geliştirme (Faz 0–5):** Tamamlandı (`50` K2 testi + `85` K1 testi = `135/135` geçti; `backend/forgery` kod kapsamı yüksek seviyede doğrulandı).
> - **Ortak Sistem Entegrasyonu:** Ekip kararı gereği son aşamadaki tek entegrasyon sorumlusuna ertelenmiştir; ortak ekip onayları (`D01–D12`, `requirements.txt`, K1 mock test güncellemeleri, `backend/forgery/__init__.py` otomatik factory ihracı) henüz tamamlanmamıştır.

---

## 1. Faz 5 White-Box ve STD Test Özeti

### 1.1. Mock / İzole Birim Testleri vs Gerçek Model Çıkarım Testleri Ayrımı
- **White-Box & İzole Birim Testleri (Stub / Temp-Cache — `test_whitebox_k2_branches.py` + önceki `test_unit_*` + SIFT birim):**
  - AI eşik sınır değerleri (`0.0`, `0.3499`, `0.35`, `0.50`, `0.65`, `0.6501`, `1.0`), olasılık clamping (`<0`, `>1`), `id2label` eksikliği, aralık dışı logit indeksi, `unsupported processor_kind`, `FileNotFoundError` / `LocalEntryNotFoundError` / `OSError` eksik ağırlık sınıflandırması, `preload=True` izolasyonu.
  - SIFT `_points_to_bbox` sıfır-genişlik koruması, `_filter_non_self_matches` kendisiyle eşleşme / uzamsal mesafe / Lowe oranı / simetrik tekilleştirme dalları, RANSAC `matrix is None`, küçük span atlama ve RANSAC döngüsü içi zaman bütçesi aşımı (`UNCERTAIN`).
- **Gerçek Model Çevrimdışı CPU & STD Testleri (`test_k2_std_suite.py` + `test_real_models_*` + `test_k2_ai_integration.py` + `test_k2_classical_integration.py`):**
  - Gerçek `SIFT`, gerçek `ConvNeXT` (CNN) ve gerçek `NYUAD ViT` ağırlıklarıyla (`HF_HUB_OFFLINE=1`, `local_files_only=True`, `trust_remote_code=False`) enjeksiyonlu FastAPI `/api/analyze` üzerinden doğrulanmıştır.

### 1.2. US-02 ve US-03 STD Senaryo Tablosu (`docs/11-std-kayit.md` ile Uyumlu)

| STD ID | İster | Senaryo | Test Fonksiyonu (`tests/api/test_k2_std_suite.py`) | Sonuç |
|---|---|---|---|---|
| **T05** | US-02 | Kontrollü copy-move görüntüsünde algoritma adı (`SIFT`), eşleşme sayısı ve orijinal piksel uzayında şüpheli bölge `bbox`'ları | `test_std_t05_us02_copy_move_detected_with_algorithm_and_bboxes` | **PASS** |
| **T06** | US-02 | Düşük dokulu/düz renkli görüntüde belirsiz (`uncertain`) durum ve boş bulgu listesi | `test_std_t06_us02_low_texture_returns_uncertain` | **PASS** |
| **T07** | US-03 | İki bağımsız gerçek AI modelinin (`convnext_ai_detector`, `vit_nyuad_ai_detector`) aynı görüntüde ayrı `score`, `label`, `score_meaning`, `threshold` üretmesi | `test_std_t07_us03_two_independent_real_ai_models_return_separate_scores` | **PASS** |
| **T08** | US-03 | Bir AI modeli hata verdiğinde (`status=error`, `score=None`, `label=None`) ikinci gerçek AI modelinin, SIFT'in ve K1 `metadata`'nın korunması | `test_std_t08_us03_single_ai_model_failure_preserves_other_model_and_modules` | **PASS** |

---

## 2. Son Entegrasyon Sorumlusu İçin Eksiksiz Teslim Kılavuzu (Aşama C)

### 2.1. K2 Servislerinin Bağlantı Yöntemleri ve Factory Etkinleştirme
- **Mevcut Durum (İzole):**
  - `backend.forgery.classical_sift.create_classical_analyzer()` → `ClassicalForgeryAnalyzer` (`SiftCopyMoveAnalyzer`)
  - `backend.forgery.ai_detectors.create_ai_analyzers(cache_dir=None, preload=False)` → `(ConvNeXt, NYUAD_ViT)` (`tuple[HuggingFaceAIForgeryAnalyzer, ...]`)
- **Otomatik Keşfi Etkinleştirme (Son Ortak Entegrasyon Adımında):**
  `backend/forgery/__init__.py` içine yalnızca **lazy-import** sarmalayıcıları eklendiğinde K1'in `ServiceRegistry.build()` sınıfı ekstra K1 kodu değiştirmeden K2'yi otomatik `"real"` olarak yükler:
  ```python
  def create_classical_analyzer():
      from backend.forgery.classical_sift import create_classical_analyzer as _factory
      return _factory()

  def create_ai_analyzers():
      from backend.forgery.ai_detectors import create_ai_analyzers as _factory
      return _factory()
  ```
  *(Üst düzeyde `cv2` veya `torch` import edilmemelidir; böylece tek bir bağımlılık eksikse diğer K2 modülü etkilenmez.)*

### 2.2. Kesin Bağımlılık Sürümleri (`Python 3.13.0`, `numpy==2.4.6` Doğrulandı)
```text
# K2 ek bağımlılıkları (mevcut K1 requirements.txt paketlerini değiştirmez)
opencv-python-headless==5.1.0.95
torch==2.15.0+cpu            # --extra-index-url https://download.pytorch.org/whl/cpu
transformers==5.27.1
safetensors==0.8.0
huggingface-hub==2.7.0
```
*(K2 için `torchvision` gerekmez; `ConvNextImageProcessorPil` ve `ViTImageProcessorPil` Pillow+NumPy ile çalışır.)*

### 2.3. Model Kimlikleri, Sabit Revision ve Güvenli İndirme Komutu
- **Model A (CNN):** `mmanikanta/ConvNeXT_AI_image_detector` | Revision: `bb63f4c062bd572ed50dcc2a28f1d67e8b8d8511` | Lisans: `apache-2.0` | `pytorch_model.bin` (`106.19 MB`, `weights_only=True` doğrulandı)
- **Model B (ViT):** `NYUAD-ComNets/NYUAD_AI-generated_images_detector` | Revision: `b0a2e665f6e40164436cae6c0c95e7e4386f7684` | Lisans: `apache-2.0` | `model.safetensors` (`327.33 MB`, AlDahoul & Zaki 2024)

**Tek Seferlik Güvenli İndirme (Repo Dışı Önbelleğe):**
```powershell
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('mmanikanta/ConvNeXT_AI_image_detector', revision='bb63f4c062bd572ed50dcc2a28f1d67e8b8d8511', allow_patterns=['config.json','preprocessor_config.json','pytorch_model.bin']); snapshot_download('NYUAD-ComNets/NYUAD_AI-generated_images_detector', revision='b0a2e665f6e40164436cae6c0c95e7e4386f7684', allow_patterns=['config.json','preprocessor_config.json','model.safetensors'])"
```

### 2.4. Çevrimdışı Çalışma Ayarları
- Çalışma zamanında her zaman `local_files_only=True` ve `trust_remote_code=False` aktiftir.
- İsteğe bağlı özel önbellek dizini: `K2_MODEL_CACHE_DIR` (varsayılan `~/.cache/huggingface/hub`).
- Tam çevrimdışı doğrulama: `HF_HUB_OFFLINE=1`. Ağırlıklar yoksa uygulama çökmez, ilgili model `status="unavailable"` (`score=None, label=None`) döner.

### 2.5. Doğrulama Test Komutları
```powershell
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe scripts/verify_release.py
.venv\Scripts\python.exe -m pytest -v tests/unit/test_forgery_classical_prototype.py tests/unit/test_forgery_classical_service.py tests/unit/test_forgery_ai_detectors.py tests/unit/test_whitebox_k2_branches.py tests/api/test_k2_classical_integration.py tests/api/test_k2_ai_integration.py tests/api/test_k2_std_suite.py --cov=backend/forgery --cov-report=term-missing
.venv\Scripts\python.exe -m pytest -q --ignore=tests/e2e/test_selenium_ui.py --cov=backend --cov-report=term-missing
.venv\Scripts\python.exe -m pytest -q tests/e2e/test_selenium_ui.py
```

### 2.6. Model Pilot Performans Özeti (Kod Kapsamından Ayrıdır)
80 görüntülük MIT pilot değerlendirmesinde (40 kalibrasyon + 40 ayrı nihai test, `Parveshiiii/AI-vs-Real@bce7ac5b`):
- **`vit_nyuad_ai_detector` (`0.50` / `0.35–0.65`):** Nihai test Accuracy **%75.0**, F1 **%77.27**, Belirsiz `%5.0`; JPEG Q=70 ve 0.5× resize altında F1 `%77.27` korundu (`|Δ|≤0.0194`). Ortalama sıcak CPU süresi `0.218s`.
- **`convnext_ai_detector` (`0.50` / `0.35–0.65`):** Nihai test Accuracy **%57.5**, F1 **%54.05**, Belirsiz **`%47.5`**; 0.5× resize altında Accuracy **`%40.0`**'a düştü. Ortalama sıcak CPU süresi `0.067s`. **Açık risk:** Eğitim veri seti belirsizliği / dağılım kayması nedeniyle ileride veri seti belgelenmiş bir CNN ile değiştirilebilir.

### 2.7. K1 & K3 Uyumluluk Gereksinimleri ve Bekleyen Ortak Entegrasyon Görevleri
- **K1 Mock Test Güncellemeleri (Zorunlu):** `backend/forgery/__init__.py` ihracı açıldığında şu 3 K1 testi (`test_registry.py:48–57`, `test_integration_scenarios.py:39–52`, `test_analysis_service.py:35–54`) ve K3 de bağlandığında `test_endpoints.py:73` kırılacaktır; son entegrasyon sorumlusu bu testleri izole `module_importer` kullanacak şekilde güncellemelidir.
- **K3 (`origin/feature/k3-person-age`, `89ed770`) Uyumluluğu:** K3 yalnızca `backend/person_age/`, `tests/person_age/` ve `docs/progress/K3.md` eklemiştir; dosya çakışması yoktur. Tek dikkat noktası `opencv-python-headless` vs `opencv-python` ve `torch`/`torchvision` sürüm birliğidir (`D08`).
- **Tamamlanmamış Ortak Görevler:** `D01–D12` ortak kararlarının kapatılması, `requirements.txt` birleştirmesi, `backend/forgery/__init__.py` ve `backend/person_age/__init__.py` otomatik keşif aktivasyonu, ortak `docs/11-std-kayit.md` birleştirmesi, SonarQube taraması ve `v1.0.0` sürüm etiketi.
