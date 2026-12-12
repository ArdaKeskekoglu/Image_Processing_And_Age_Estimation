# K2 – Faz 3 (US-03) İki Bağımsız AI Sahtecilik Modeli Teknik Raporu (`P3-K2`)

> **Durum Ayrımı (Şeffaflık Kuralı):**
> - **İzole K2 AI Servisi (US-03):** Tamamlandı, izole birim testleri (`5`), gerçek çevrimdışı CPU model çıkarım testleri (`2`) ve enjeksiyonlu API entegrasyon testleri (`2`) ile doğrulandı (`9/9` yeni test, toplam `32/32` K2 testi, `117/117` genel regresyon).
> - **Otomatik Sistem Entegrasyonu (`ServiceRegistry.build()`):** Henüz etkinleştirilmedi (`create_ai_analyzers` ve `create_classical_analyzer` henüz `backend/forgery/__init__.py` üzerinden ihraç edilmiyor) çünkü K1'in 3 mock testi ekip koordinasyonu beklemektedir.

---

## 1. Kurulan Paketler ve Sürümleri (Yalnızca `.venv` İçine)

Ortak `requirements.txt` ve `pyproject.toml` değiştirilmedi; önce `pip install --dry-run` ile Python `3.13.0`, `numpy==2.4.6` ve `opencv-python-headless==5.1.0.95` uyumluluğu doğrulandı:

- `torch==2.15.0+cpu` *(resmi PyTorch CPU wheel indeksi)*
- `transformers==5.27.1`
- `safetensors==0.8.0`
- `huggingface-hub==2.7.0`
- `torchvision`: **Gerekmedi** (`ConvNextImageProcessorPil` ve `ViTImageProcessorPil` doğrudan Pillow+NumPy ile çalışır).
- `python -m pip check` → `No broken requirements found.`

---

## 2. İndirilen Modeller, Revision ve Güvenli Yükleme Kanıtları

Ağırlıklar yalnızca repo dışı yerel Hugging Face önbelleğine (`C:\Users\keske\.cache\huggingface\hub\`) indirildi; `scripts/verify_release.py` ve `git status` ile repo içinde hiçbir model ağırlığı/önbellek bulunmadığı doğrulandı.

| Özellik | Model A (CNN) | Model B (Vision Transformer) |
|---|---|---|
| **Model Adı (`AIModelResult.name`)** | `convnext_ai_detector` | `vit_nyuad_ai_detector` |
| **Repo ID** | `mmanikanta/ConvNeXT_AI_image_detector` | `NYUAD-ComNets/NYUAD_AI-generated_images_detector` |
| **Sabitlenen Revision (`sha`)** | `bb63f4c062bd572ed50dcc2a28f1d67e8b8d8511` | `b0a2e665f6e40164436cae6c0c95e7e4386f7684` |
| **Doğrulanan Mimari** | `ConvNextForImageClassification` | `ViTForImageClassification` |
| **Lisans** | `apache-2.0` | `apache-2.0` |
| **Ağırlık Formatı & Boyutu** | `pytorch_model.bin` (106.19 MB) — PyTorch 2.15 + transformers 5.27 ile `weights_only=True` güvenli yükleme doğrulandı | `model.safetensors` (327.33 MB) |
| **Güvenlik & Çevrimdışı Bayraklar** | `trust_remote_code=False`, `local_files_only=True`, `HF_HUB_OFFLINE=1` doğrulandı | `trust_remote_code=False`, `local_files_only=True`, `HF_HUB_OFFLINE=1` doğrulandı |
| **Doğrulanan `id2label` & Skor Formülü** | `{0: 'FAKE', 1: 'REAL'}` → `score = P(FAKE)` | `{0: 'dalle', 1: 'real', 2: 'sd'}` → `score = 1.0 - P(real)` |
| **Geçici Eşik Politikası** | `0.35 / 0.65` *(Faz 4 kalibrasyonu bekleyen geçici değerler; kesin kanıt değil)* | `0.35 / 0.65` *(Faz 4 kalibrasyonu bekleyen geçici değerler; kesin kanıt değil)* |

---

## 3. Gerçek Çevrimdışı CPU Çıkarım ve Performans Ölçümleri

**Ölçüm Koşulları:** Windows, Python `3.13.0`, CPU (`torch==2.15.0+cpu`, GPU kullanılmadı), `HF_HUB_OFFLINE=1`, `torch.inference_mode()`, `tracemalloc` + `time.perf_counter()`, `320×240` deterministik sentetik test görüntüleri (kişisel veri yok).

| Model | İlk Yükleme | İlk Çıkarım | Sonraki Çıkarım | Tepe Bellek (`tracemalloc`) | `nat_jpeg` (sentetik degrade) | `syn_png` (sentetik grafik) |
|---|---|---|---|---|---|---|
| **`convnext_ai_detector`** | `14.487s` *(ilk `torch`/`transformers` import dahil; sıcak import sonrası `0.209s`)* | `0.080s` | `0.042s` | `162.0 MB` | `status=ok`, `score=0.6773`, `elevated_synthetic_signal` | `status=ok`, `score=0.7204`, `elevated_synthetic_signal` |
| **`vit_nyuad_ai_detector`** | `0.452s` | `0.122s` | `0.116s` | `332.8 MB` | `status=ok`, `score=0.0015`, `low_synthetic_signal` | `status=ok`, `score=0.0018`, `low_synthetic_signal` |

> **Önemli Gözlem:** İki model aynı sentetik grafiklerde farklı tepki vermektedir (`vit_nyuad_ai_detector` DALL-E/SD diffusion artefaktlarına odaklıdır; `convnext_ai_detector` ise veri seti belirsiz bir CNN sınıflandırıcıdır). Bu bulgu, iki modelin skorlarının **birleştirilmemesi gerektiğini** ve Faz 4'te gerçek fotoğraflar + gerçek AI-üretimi örnekler üzerinde model bazlı kalibrasyon yapılmasının zorunluluğunu somut biçimde doğrulamaktadır.

---

## 4. Test Ayrımı ve Regresyon Özeti

- **İzole Birim Testleri (`tests/unit/test_forgery_ai_detectors.py` — `test_unit_*`):** **5 passed** (skor/etiket matematiği, boş önbellek `UNAVAILABLE`, bozuk ağırlık `ERROR`, bozuk görüntü/çıkarım hatası `ERROR`, paket ihraç izolasyonu).
- **Gerçek Model Çevrimdışı CPU Testleri (`test_real_models_*` + `test_k2_ai_integration.py`):** **4 passed** (JPEG/PNG/animasyonlu GIF ilk kare gerçek çıkarım, eşzamanlı 4 thread tek seferlik `load_count == 1`, SIFT + 2 gerçek AI modeli API entegrasyonu, kısmi AI eksik ağırlık hatasında 2. AI modeli + SIFT + K1 metadata izolasyonu).
- **K2 Kapsamı:** `backend/forgery` toplam **%95** (`ai_detectors.py` **%94**, `classical_sift.py` **%95**, `image_loader.py` **%99**).
- **Tam Regresyon:** **117 / 117 PASSED** (`85` K1 [78 non-E2E + 7 Selenium E2E] + `32` K2; `0` başarısız, `0` atlanan).

---

## 5. Faz 4 İçin K1 (Yusuf Arda) ve K3 (Berat) Koordinasyon İhtiyaçları

1. **K1 (Yusuf Arda) ile Koordinasyon:**
   - Otomatik `ServiceRegistry.build()` keşfini açmadan önce K1'in 3 mock testinin (`test_registry.py`, `test_integration_scenarios.py`, `test_analysis_service.py`) izole `module_importer` kullanacak şekilde güncellenmesi.
   - İlk soğuk istekte `torch`/`transformers` import + yükleme süresi (~14.5s) 30 sn modül timeout sınırının altındadır; ancak uygulama açılışında (`ServiceRegistry.build`) opsiyonel preload veya mevcut lazy-load stratejisi K1 ile netleştirilmelidir.
2. **K3 (Berat) ile Koordinasyon:**
   - Ortak `requirements.txt` (`D08`) için `opencv-python-headless==5.1.0.95`, `torch==2.15.0+cpu`, `transformers==5.27.1`, `safetensors==0.8.0` sürümlerinin K3'ün YOLO / yüz / yaş bağımlılıklarıyla (`ultralytics` vb.) uyumluluğu birlikte doğrulanmalıdır.
   - Faz 4 değerlendirme seti ve Faz 5 ortak STD birleştirme (`docs/11-std-kayit.md`) planlanmalıdır.
