# K2 – Faz 4 (Aşama B) Ortak Entegrasyon, Bağımlılık ve Çevrimdışı Kurulum Rehberi (`P4-K2`)

> **Amaç:** K2 modüllerinin (`backend/forgery`) K1 (`backend/app`) ve ileride K3 (`backend/person_age`) ile çakışmasız, tekrarlanabilir ve güvenli biçimde otomatik keşfe geçirilmesi için ekip koordinasyon planıdır. Bu belgede hiçbir K1/K3 kodu veya ortak dosya değiştirilmemiştir.

---

## 1. Yusuf Arda (K1) İçin Mock Test Güncelleme Listesi

`backend/forgery/__init__.py` içinden `create_classical_analyzer` ve `create_ai_analyzers` ihraç edildiği anda `ServiceRegistry.build()` K2'yi otomatik `"real"` olarak yükleyecektir. Bu geçişte aşağıdaki **3 K1 testi hemen**, **1 K1 testi ise K3 eklendiğinde** kırılacaktır:

| # | Test Dosyası ve Fonksiyonu | Etkilenen Satırlar | Neden Kırılır? | Önerilen Bağımsız Test Değişikliği (K1 Sorumluluğu) |
|---|---|---|---|---|
| 1 | `tests/unit/test_registry.py::test_default_registry_uses_real_k1_and_mock_k2_k3` | L48–L57 | Çıplak `ServiceRegistry.build()` K2 paketini bulup `classical.mode == "real"` ve `ai_models.mode == "real"` döner. | Mock fallback testini `ServiceRegistry.build(module_importer=_missing_k2_k3_importer)` ile izole et; böylece mock davranışı repoda K2/K3 olsa bile deterministik biçimde sınanır. |
| 2 | `tests/api/test_integration_scenarios.py::test_get_modules_default_phase3_status` | L39–L52 | `create_app()` varsayılan registry'yi kullandığı için `/api/modules` yanıtında K2 `"real"` görünür. | Mock fallback API testi için `ServiceRegistry.build(module_importer=_missing_importer)` enjekte edilmiş `create_app(analysis_service=...)` kullan; gerçek keşif testi ise ayrı testte doğrulansın. |
| 3 | `tests/unit/test_analysis_service.py::test_default_service_runs_real_metadata_and_transparent_mocks` | L35–L54 | Çıplak `AnalysisService()` K2 için `UNAVAILABLE` yerine gerçek SIFT/AI sonucu üretir. | Mock yer tutucu davranışını açık `MockClassicalForgeryAnalyzer` / `MockAIForgeryAnalyzer` / `MockPersonAgeAnalyzer` veya izole `module_importer` ile test et. |
| 4 | `tests/api/test_endpoints.py::test_t01_valid_jpeg_upload_and_no_disk_persistence` | L73 | `assert any("mock" in w.lower() for w in parsed.warnings)` — K2 varken K3 hâlâ mock olduğu için geçer, **K3 de eklenince kırılır**. | Mock uyarısı beklentisini yalnızca `service.has_mock_modules` durumunda kontrol et veya bu satırı izole mock testine taşı. |

---

## 2. Kesin K2 Bağımlılık Sürümleri ve Berat (K3) Uyumluluk Analizi

Ekip onayıyla ortak `requirements.txt` (`D08`) dosyasına eklenmesi önerilen ve `.venv` (Python `3.13.0`, `numpy==2.4.6`) içinde `pip check` + 117 testle doğrulanmış K2 bağımlılıkları:

```text
# K2 (US-02 Klasik & US-03 AI) — CPU varsayılan
opencv-python-headless==5.1.0.95
torch==2.15.0+cpu          # --extra-index-url https://download.pytorch.org/whl/cpu
transformers==5.27.1
safetensors==0.8.0
huggingface-hub==2.7.0
```

### Berat (K3 — YOLO / Yüz / Yaş) İle Olası Çakışma Noktaları
1. **`opencv-python` vs `opencv-python-headless`:** K3 eğer `ultralytics` kurarsa `ultralytics` varsayılan olarak GUI'li `opencv-python` paketi isteyebilir; aynı ortamda hem `opencv-python` hem `opencv-python-headless` bulunması DLL/import çakışmasına yol açabilir. **Çözüm:** Ekipçe `opencv-python-headless` üzerinde mutabık kalınmalı veya tek bir OpenCV paketi seçilmelidir.
2. **`torch` / `torchvision` ve `numpy==2.4.6`:** K2 için `torchvision` gerekmemiştir; K3 (`ultralytics` / yüz-yaş modelleri) `torchvision` gerektirirse `torch==2.15.0+cpu` ile eşleşen `torchvision` sürümü aynı CPU wheel indeksinden kurulmalıdır.
3. **Python 3.13 Wheel Kontrolü:** K3'ün seçeceği yaş/yüz kütüphanesi (ör. `insightface`, `deepface`, `onnxruntime`, `ultralytics`) Python 3.13 wheel desteklemiyorsa ekipçe `D08` kapsamında Python 3.12'ye geçiş kararı alınmalıdır.

---

## 3. Ekip İçin Güvenli ve Çevrimdışı Model Hazırlama Rehberi

Model ağırlıkları **hiçbir zaman repoya eklenmez** (`scripts/verify_release.py` yasaklar). Her ekip üyesi kendi makinesinde tek seferlik şu hazırlığı yapar:

1. **Sanal Ortam & Bağımlılıklar:**
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   .venv\Scripts\python.exe -m pip install opencv-python-headless==5.1.0.95
   .venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu transformers==5.27.1 safetensors==0.8.0
   ```
2. **Sabit Revision Ağırlıklarının Repo Dışı Önbelleğe İndirilmesi:**
   ```powershell
   .venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('mmanikanta/ConvNeXT_AI_image_detector', revision='bb63f4c062bd572ed50dcc2a28f1d67e8b8d8511', allow_patterns=['config.json','preprocessor_config.json','pytorch_model.bin']); snapshot_download('NYUAD-ComNets/NYUAD_AI-generated_images_detector', revision='b0a2e665f6e40164436cae6c0c95e7e4386f7684', allow_patterns=['config.json','preprocessor_config.json','model.safetensors'])"
   ```
3. **Çevrimdışı Çalışma Doğrulaması:**
   - İsteğe bağlı özel önbellek dizini için `K2_MODEL_CACHE_DIR` ortam değişkeni desteklenir (varsayılan `~/.cache/huggingface/hub`).
   - Çalışma zamanında her zaman `local_files_only=True` ve `trust_remote_code=False` kullanılır; internet kesildiğinde veya `HF_HUB_OFFLINE=1` ayarlandığında modeller sorunsuz çalışır. Ağırlıklar indirilmemişse sistem çökmez, ilgili model `status="unavailable"` döner.

---

## 4. Otomatik Factory İhracına Geçiş Planı ve Preload Değerlendirmesi

### 4.1. Kontrollü Geçiş Sırası
1. K1 (Yusuf Arda) Bölüm 1'deki 4 mock testini izole `module_importer` kullanacak şekilde güncelleyip `main`'e alır.
2. Ekip (`K1 + K2 + K3`), `requirements.txt` ve `D05/D06/D08/D10` kararlarını onaylar.
3. K2, `backend/forgery/__init__.py` içine yalnızca lazy-import sarmalayıcılı `create_classical_analyzer` ve `create_ai_analyzers` ihracını ekler (eksik `cv2` veya `torch` paketinin tüm paketi bozmasını engellemek için fonksiyon içi lazy import korunur).
4. Tüm K1 + K2 + Selenium E2E regresyonu ve `scripts/verify_release.py` yeniden çalıştırılarak PR açılır.

### 4.2. Opsiyonel Model Preload Değerlendirmesi
- **Mevcut Lazy-Load Davranışı:** Uygulama başlangıcı (`create_app()`) hızlıdır (<0.5s); ilk `/api/analyze` isteğinde `convnext_ai_detector` soğuk yüklemesi `~10.7s` (ilk `torch`/`transformers` import dahil), `vit_nyuad_ai_detector` `~0.6s` sürer — her ikisi de 30 sn modül timeout'unun altındadır. Sonraki tüm istekler `~0.07s` ve `~0.22s` sürer.
- **Opsiyonel Preload (`K2_PRELOAD_AI_MODELS=1` veya `create_ai_analyzers(preload=True)`):** Demo/sunum ortamında ilk isteğin 10 saniye beklememesi için faydalıdır; ancak birim/CI testlerinde her `create_app()` çağrısını yavaşlatacağı için **varsayılan olarak `preload=False` (lazy-load)** kalması, yalnızca canlı sunucu/demo için ortam değişkeniyle açılabilir olması önerilir.
