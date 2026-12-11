# K1 – Final Teknik Mimari ve Sistem Özeti (`P7-K1`)

> **Not:** Bu belge K1'in Faz 0–7 sonunda teslim ettiği uygulama mimarisinin son durumunu özetler. Mevcut [docs/03-teknik-mimari.md](03-teknik-mimari.md) ve [docs/10-api-sozlesmesi.md](10-api-sozlesmesi.md) ana proje dosyalarına dokunulmamıştır.

---

## 1. Katmanlı Sistem Akışı

```mermaid
flowchart TD
    UI["Tarayıcı Arayüzü (frontend/)<br/>Tek Yükleme • Önizleme • 4 Sonuç Bölümü"]
    API["FastAPI Uygulaması (backend/app/main.py)<br/>GET / • GET /health • GET /api/modules • POST /api/analyze"]
    MW["Middleware ve Başlıklar<br/>X-Request-Id • nosniff • Cache-Control: no-store"]
    VAL["İçerik Doğrulama (backend/app/validators.py)<br/>Content-Length • 10 MB • 20 MP • Pillow verify+load • GIF Kare 0"]
    REG["Merkezi Yükleyici (backend/app/registry.py)<br/>ServiceRegistry • Strategy Keşfi • Mock/Error Yedekleme"]
    ORC["Orkestratör (backend/app/services.py)<br/>AnalysisService • Modül Zaman Aşımı • Sözleşme Koruması"]

    M1["K1 MetadataService (US-04)<br/>EXIF • PNG • GIF • XMP(XXE) • C2PA"]
    M2["K2 ClassicalForgeryAnalyzer (US-02)<br/>backend.forgery (Strategy / Mock)"]
    M3["K2 AIForgeryAnalyzer x2 (US-03)<br/>backend.forgery (Strategy / Mock)"]
    M4["K3 PersonAgeAnalyzer (US-05/06)<br/>backend.person_age (Strategy / Mock)"]

    RES["Ortak JSON Yanıtı (backend/schemas/analysis.py)<br/>AnalysisResponse / ErrorResponse"]

    UI --> MW --> API --> VAL --> ORC
    REG --> ORC
    ORC --> M1 --> RES
    ORC --> M2 --> RES
    ORC --> M3 --> RES
    ORC --> M4 --> RES
    RES --> UI
```

---

## 2. Sabitlenen Dizin ve Sorumluluk Yapısı

| Dizin / Dosya | Sahip | Rol |
|---|---|---|
| `backend/schemas/analysis.py` | Ortak (K1 koordine) | Pydantic v2 kontrat modelleri (`AnalysisResponse`, `HealthResponse`, `ErrorResponse`, sınır sabitleri) |
| `backend/schemas/interfaces.py` | Ortak (K1 koordine) | Strategy/Protocol arayüzleri (`MetadataAnalyzer`, `ClassicalForgeryAnalyzer`, `AIForgeryAnalyzer`, `PersonAgeAnalyzer`) |
| `backend/app/config.py` | K1 | Ortam değişkeni ayarları (`MAX_FILE_SIZE_MB`, `MAX_MEGAPIXELS`, `MODULE_TIMEOUT_SECONDS`, gizlilik varsayılanları) |
| `backend/app/validators.py` | K1 (`US-01`) | Gerçek içerikten format/bütünlük doğrulama (`400/413/415`) ve GIF ilk kare politikası |
| `backend/app/metadata.py` | K1 (`US-04`) | EXIF, PNG text, GIF yorum, XXE korumalı XMP ve C2PA belirteç ayrıştırması (`found` / `not_found` / `unreadable`) |
| `backend/app/registry.py` | K1 | Merkezi modül/model yükleyici (`backend.forgery` ve `backend.person_age` otomatik keşfi) |
| `backend/app/services.py` | K1 | Modül bazlı zaman aşımı, istisna ve sözleşme ihlali izolasyonu (`AnalysisService`) |
| `backend/app/mocks.py` | K1 | Açıkça etiketli mock yer tutucular (gerçek model sonucu yerine sunulmaz) |
| `backend/app/main.py` | K1 | FastAPI uygulaması, sınırlı parça okuma, `asyncio.to_thread`, güvenlik/gizlilik başlıkları ve statik UI sunumu |
| `frontend/` | K1 | Bootstrap 5 + çevrimdışı güvenli duyarlı CSS, canlı modül şeridi, iptal/tekrar deneme, klasik/kişi `<canvas>` çizimi ve ham JSON paneli |
| `backend/forgery/` | K2 (`US-02/03`) | Klasik ve 2 AI sahtecilik modülü (eklendiğinde `ServiceRegistry` otomatik bağlar) |
| `backend/person_age/` | K3 (`US-05/06`) | Kişi, yüz ve yaş tahmini modülü (eklendiğinde `ServiceRegistry` otomatik bağlar) |
| `tests/` | Ortak | `contract/`, `unit/` (White-Box), `api/` (STD `T01–T04`, `T09`), `e2e/` (Selenium Headless Chrome) |
| `scripts/verify_release.py` | K1 | Teslim öncesi paketleme, bağımlılık ve gizlilik/hijyen doğrulama betiği |

---

## 3. API Uçları ve Hata Sözleşmesi

| Uç | Yöntem | Başarılı Yanıt | Hata / Özel Durumlar |
|---|---|---|---|
| `/` | `GET` | `200 text/html` (Web arayüzü) | — |
| `/health` | `GET` | `200 HealthResponse` (`status: ok \| degraded`) | Modül başlatma hatasında `degraded` |
| `/api/modules` | `GET` | `200 ModulesStatusResponse` | Her modül için `real \| mock \| error` ayrımı |
| `/api/analyze` | `POST` (`multipart`, `file`) | `200 AnalysisResponse` + `X-Analysis-Id` + `Cache-Control: no-store` | `400 INVALID_IMAGE`, `413 FILE_TOO_LARGE` / `IMAGE_RESOLUTION_EXCEEDED`, `415 UNSUPPORTED_MEDIA_TYPE`, `500 INTERNAL_ERROR` |

---

## 4. Güvenlik, Gizlilik ve Etik Tasarım Sınırları
- **Depolama yok:** Yüklenen görüntüler yalnızca bellek içi byte akışı olarak işlenir; `uploads/` klasörü oluşturulmaz, dosya diske kaydedilmez ve harici servislere gönderilmez.
- **Kısmi arıza izolasyonu:** Geçerli bir görüntüde bir modül hata verir, zaman aşımına uğrar veya sözleşmeye aykırı çıktı üretirse yalnızca o modül `error` (`person_count: null`) olur; diğer sonuçlar korunur.
- **Kesin kanıt yokluğu:** Metadata'da AI etiketi bulunmaması gerçeklik kanıtı değildir; C2PA kriptografik imza doğrulaması yapılmaz; yaş tahmini yaklaşıktır ve kimlik tespiti, erişim kontrolü veya hukuki karar için kullanılmaz.
- **Veritabanı:** İlk sürümde kalıcı geçmiş kapsam dışı olduğundan veritabanı ve normalizasyon uygulanmamıştır ([03-teknik-mimari.md](03-teknik-mimari.md)).
