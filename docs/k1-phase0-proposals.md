# K1 – Faz 0 Koordinasyon, Sözleşme ve Karar Önerileri (`P0-K1`)

> **Amaç:** [AGENTS.md](../AGENTS.md) gereği ortak proje belgeleri (`02-ekip-ve-sartname.md`, `03-teknik-mimari.md`, `07-kararlar.md`, `10-api-sozlesmesi.md`) ekip onayı ile güncellenir. Ana proje dosyaları değiştirilmeden K1'in Faz 0 (`P0-K1`) öneri ve kurulum çıktıları bu belgede derlenmiştir.

---

## 1. Sabitlenen Dizin Yapısı Önerisi (Faz 0)

```text
Image_Processing_And_Age_Estimation/
├── backend/
│   ├── __init__.py
│   ├── schemas/                 # Ortak API şemaları ve Strategy arayüzleri (ekip onayı ile değişir)
│   │   ├── __init__.py
│   │   ├── analysis.py          # Pydantic v2 modelleri (AnalysisResponse, HealthResponse, ErrorResponse)
│   │   └── interfaces.py        # MetadataAnalyzer, ClassicalForgeryAnalyzer, AIForgeryAnalyzer, PersonAgeAnalyzer
│   ├── app/                     # K1 (Faz 1+): FastAPI uygulaması, doğrulama, metadata, orkestrasyon
│   ├── forgery/                 # K2 (Faz 1+): klasik (US-02) ve AI sahtecilik (US-03) servisleri
│   └── person_age/              # K3 (Faz 1+): kişi/yüz tespiti (US-05) ve yaş tahmini (US-06) servisleri
├── frontend/                    # K1 (Faz 1+): Bootstrap tabanlı tek yükleme ve 4 bölümlü sonuç arayüzü
├── tests/
│   ├── contract/
│   │   └── test_api_contract.py # Faz 0 ortak şema ve kontrat testleri
│   └── fixtures/
│       └── sample_analysis_response.json  # Örnek JSON fixture (gerçek analiz değildir)
├── docs/
│   ├── k1-phase0-wireframe.md   # UI/UX wireframe teknik özeti
│   ├── k1-wireframe.html        # Tarayıcıda açılabilir statik wireframe taslağı
│   └── k1-phase0-proposals.md   # Bu belge
├── requirements.txt             # Faz 0 çekirdek API/test bağımlılıkları
├── pyproject.toml               # pytest yapılandırması
└── .env.example                 # Sınır ve gizlilik ayar şablonu
```

---

## 2. Ortak API Sözleşmesi v1 Özeti (`backend/schemas/analysis.py`)

[docs/10-api-sozlesmesi.md](10-api-sozlesmesi.md) içindeki v0 örneğiyle **tam geriye dönük uyumlu** olacak şekilde Pydantic v2 kontratı oluşturuldu:

- **Uçlar:**
  - `POST /api/analyze` (`multipart/form-data`, alan adı `file`) -> `200 OK` (`AnalysisResponse`)
  - `GET /health` -> `200 OK` (`HealthResponse`)
- **HTTP Hata Kodları (`ErrorResponse`):**
  - `400`: `INVALID_IMAGE` (bozuk, okunamayan veya uzantı/içerik uyumsuz dosya)
  - `413`: `FILE_TOO_LARGE` (> 10 MB) veya `IMAGE_RESOLUTION_EXCEEDED` (> 20 MP)
  - `415`: `UNSUPPORTED_MEDIA_TYPE` (izinli olmayan gerçek format)
  - `500`: `INTERNAL_ERROR` (beklenmeyen sunucu hatası)
- **Zorunlu Kontrat Kuralları:**
  - `status` değerleri tüm modüllerde yalnızca `ok | uncertain | unavailable | error`.
  - `image_info`: `format`, `width`, `height` zorunlu; GIF için `is_animated`, `frame_analyzed=0` ve `frame_policy_note` alanları tanımlı.
  - `metadata.tag_state`: `found | not_found | unreadable` ayrımı ile "etiket bulunamadı" (gerçeklik kanıtı değil) ve "okunamadı" durumları ayrıştırılır.
  - `ai_models`: her model ayrı nesne; `error` veya `unavailable` durumunda `score` ve `label` zorunlu olarak `null`.
  - `persons` & `person_count`: `bbox` ve opsiyonel `face_bbox` orijinal piksel uzayında `[x1, y1, x2, y2]` ve görüntü sınırları içinde doğrulanır; geçici sıra `id >= 1` benzersizdir. Kişi tespiti başarısızsa `person_count: null` (asla `0` değil) ve `persons: []`.
  - `age_estimate`: `null` veya `{estimated_age, range_min, range_max, unit: "years"}`. `age_status` `error`/`unavailable` ise `age_estimate` zorunlu `null`.

---

## 3. Faz 0 Karar Kaydı (`D01–D12`) İçin K1 Değerlendirmesi

| ID | Konu | K1 Durumu / Önerisi | Beklenen Onay |
|---|---|---|---|
| D01 | Teslim tarihi ve isimler | İsimler yerel `02-ekip-ve-sartname.md` taslağında girilmiş (`Yusuf arda`, `Arda Keşkekoğlu`, `Berat Kaygısız`); teslim tarihi ve imzalar eksik. | K1 + K2 + K3 |
| D02 | Puan toplamı (80 + 20) | Kalan 20 puanın dağılımı öğretim elemanına sorulacak. | Öğretim elemanı |
| D03 | GIF politikası | İlk kare (`frame_analyzed=0`) analizi ve arayüzde açık uyarı önerilir; şemaya eklendi. | Öğretim elemanı + Ekip |
| D04 | White Box araçları | `pytest` + `pytest-cov` (White Box) ve `Selenium` (ek UI/Black Box) önerilir. | Öğretim elemanı |
| D05 | Klasik sahtecilik | K2 sorumluluğunda — K1 dokunmadı. | K2 + Ekip |
| D06 | AI modelleri | K2 sorumluluğunda — iki ayrı `AIForgeryAnalyzer` stratejisi arayüzü hazırlandı. | K2 + Ekip |
| D07 | Kişi ve yaş modelleri | K3 sorumluluğunda — `PersonAgeAnalyzer` arayüzü ve `AgeEstimate` şeması hazırlandı. | K3 + Ekip |
| D08 | Ortam ve Python sürümü | **Kritik risk:** Yerel ortamda yalnızca Python 3.14 kurulu. FastAPI/Pydantic/Pillow/pytest sorunsuz çalışıyor; ancak K2/K3 ML kütüphanelerinin (OpenCV, PyTorch/TensorFlow, YOLO) Python 3.14 wheel uyumluluğu test edilmeli; gerekirse ekipçe Python 3.11 veya 3.12 `.venv` sabitlenmelidir. | K1 + K2 + K3 |
| D09 | API / limitler | 10 MB, 20 MP, zorunlu formatlar `JPEG/PNG/GIF` (`WEBP` varsayılan kapalı, `.env.example` üzerinden yapılandırılabilir), `age_estimate` aralık/nokta nesnesi önerilir. | K1 + K2 + K3 |
| D10 | Ölçüm ve eşikler | K2/K3 pilot sonuçları sonrası ekipçe belirlenecek. | K2 + K3 + K1 |
| D11 | SonarQube kurulumu | K3 liderliğinde kalite kapsamı ve kurulum yolu belirlenecek (`pytest --cov` XML raporu uyumlu). | K3 + Ekip |
| D12 | Antigravity kuralları | `AGENTS.md` oturuma otomatik yüklendiği ve `.agent/rules/project.md` erişilebilir olduğu doğrulandı. | K1 (Doğrulandı) |

---

## 4. GitHub Repo ve Projects Panosu Kontrol Listesi (K1)

Uzak repo bağlantısı doğrulandı: `https://github.com/ArdaKeskekoglu/Image_Processing_And_Age_Estimation.git` (yerel çalışma dalı: `feature/k1-p0-setup`).

GitHub web arayüzünden K1 tarafından tamamlanacak manuel kontrol adımları (`gh` CLI kurulu olmadığı için):
1. **Collaborators:** K1, K2, K3 hesaplarının repoya yazma yetkisiyle eklendiğini doğrula.
2. **Branch Protection (`main`):** Plan destekliyorsa `main` için doğrudan push engeli ve en az 1 PR inceleme şartını etkinleştir (desteklemiyorsa ekip kuralı olarak uygula).
3. **GitHub Projects Panosu:** Sütunları `Backlog → Ready → In progress → Review → Test → Done` olarak oluştur.
4. **Issue Kartları (24 adet):** [docs/08-gorev-kartlari.md](08-gorev-kartlari.md) tablosundaki `P0-K1` .. `P7-K3` satırlarını `.github/ISSUE_TEMPLATE/task.yml` şablonuyla issue olarak aç ve panoya bağla (`P0-K1`, `P0-K2`, `P0-K3` -> `In progress`).
5. **Şartname Onayı:** Teslim tarihi belirlendikten sonra `docs/02-ekip-ve-sartname.md` ve `docs/07-kararlar.md` üç üyenin ortak onayıyla güncellenir.
