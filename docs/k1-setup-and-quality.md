# K1 – Kurulum, Çalıştırma ve Kalite Kılavuzu (`P6-K1`)

> **Not:** Mevcut ana [README.md](../README.md) dosyası ekip ortak belgesi olduğu için değiştirilmeden bırakılmıştır; Faz 7 kapanışında üç üyenin ortak onayıyla `README.md` içine özetlenebilir.

---

## 1. Sistem Gereksinimleri
- **Python:** K1 uygulaması (`FastAPI`, `Pydantic`, `Pillow`, `pytest`, `selenium`) Python `3.11+` (yerelde `3.14.4` ile doğrulandı) üzerinde çalışır.
  - **Önemli Ekip Notu (`D08`):** K2 (OpenCV, PyTorch/TensorFlow) ve K3 (YOLO/yüz/yaş modelleri) paketlerinin Python `3.14` wheel desteği kısıtlı olabilir; K2/K3 birleşiminde ekipçe ortak Python `3.11` veya `3.12` sanal ortamı (`.venv`) önerilir.
- **Tarayıcı (yalnız Selenium E2E için):** Güncel Google Chrome veya Microsoft Edge (Selenium 4 yerleşik Selenium Manager ile sürücüyü otomatik yönetir).
- **Gizlilik Varsayılanı:** Uygulama yüklenen görüntüleri bellekte işler; varsayılan olarak diske yazmaz ve dış hizmetlere göndermez.

---

## 2. Temiz Ortamda Kurulum

### Windows (PowerShell)
```powershell
git clone https://github.com/ArdaKeskekoglu/Image_Processing_And_Age_Estimation.git
cd Image_Processing_And_Age_Estimation

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### Linux / macOS
```bash
git clone https://github.com/ArdaKeskekoglu/Image_Processing_And_Age_Estimation.git
cd Image_Processing_And_Age_Estimation

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

---

## 3. Uygulamayı Başlatma

Proje kök dizininde:
```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Erişim noktaları:
- **Web Arayüzü:** `http://127.0.0.1:8000/`
- **Sağlık Durumu:** `http://127.0.0.1:8000/health`
- **Modül Hazırlık Durumları:** `http://127.0.0.1:8000/api/modules`
- **API Belgeleri (OpenAPI/Swagger):** `http://127.0.0.1:8000/docs`
- **Analiz Ucu:** `POST http://127.0.0.1:8000/api/analyze` (`multipart/form-data`, alan adı `file`)

### Ortam Değişkenleri (`.env.example`)
| Değişken | Varsayılan | Açıklama |
|---|---:|---|
| `MAX_FILE_SIZE_MB` | `10` | Azami yükleme dosya boyutu (MB); aşımında HTTP `413` |
| `MAX_MEGAPIXELS` | `20` | Azami piksel çözünürlüğü (MP); aşımında HTTP `413` |
| `MODULE_TIMEOUT_SECONDS` | `30.0` | Modül bazlı zaman aşımı süresi (sn); aşımında yalnızca ilgili modül izole `error` döner |
| `ALLOWED_FORMATS` | `JPEG,PNG,GIF` | İçerikten doğrulanan izinli görüntü formatları |
| `ALLOW_WEBP` | `false` | İsteğe bağlı WEBP desteği |
| `GIF_ANALYZE_FIRST_FRAME_ONLY` | `true` | GIF görüntülerde yalnızca ilk kare (`kare 0`) politikası |
| `PERSIST_UPLOADS` | `false` | Görüntüler varsayılan olarak saklanmaz |

---

## 4. Testlerin ve Kapsam Raporunun Çalıştırılması

### Tüm Test Paketi (White-Box + API + Kontrat + Selenium E2E)
```powershell
python -m pytest -v --cov=backend --cov-report=term-missing
```

### Yalnızca Hızlı White-Box / API / Kontrat Testleri (Tarayıcısız)
```powershell
python -m pytest tests/contract tests/unit tests/api -v --cov=backend --cov-report=term-missing
```

### Yalnızca Selenium UI/Black-Box E2E Testleri
```powershell
python -m pytest tests/e2e/test_selenium_ui.py -v
```

### SonarQube İçin XML Kapsam Raporu Üretimi (K3 Entegrasyonu)
```powershell
python -m pytest --cov=backend --cov-report=xml
```
Üretilen `coverage.xml` dosyası [.gitignore](../.gitignore) kapsamındadır (repoya commit edilmez) ve [sonar-project.properties](../sonar-project.properties) içinde `sonar.python.coverage.reportPaths=coverage.xml` olarak tanımlıdır.

```powershell
sonar-scanner
```
*(SonarQube sunucusu ve proje belirteci K3 koordinasyonunda yapılandırılır.)*

---

## 5. K2 ve K3 Modül Entegrasyon Sözleşmesi

[backend/app/registry.py](../backend/app/registry.py) aşağıdaki fabrika fonksiyonlarını otomatik keşfeder; paket veya fonksiyon henüz yoksa açıkça etiketli mock (`unavailable`) devreye girer:
- **K2 (`backend/forgery/__init__.py`):**
  - `create_classical_analyzer() -> ClassicalForgeryAnalyzer`
  - `create_ai_analyzers() -> Sequence[AIForgeryAnalyzer]`
- **K3 (`backend/person_age/__init__.py`):**
  - `create_person_age_analyzer() -> PersonAgeAnalyzer`

---

## 6. Faz 6 (`P6-K1`) Kalite ve İyileştirme Özeti

| Bulgu / Alan | Yapılan İyileştirme | Dosya |
|---|---|---|
| Tekrarlanan modül import ve hata yakalama blokları (3 keşif metodu + 124 satırlık `build()`) | Ortak `_import_module_safe`, `_discover_single_analyzer`, `_describe_injected_ai` yardımcılarına ayrıştırıldı | `backend/app/registry.py` |
| 122 satırlık `validate_image_bytes` ve Pass-1/Pass-2 hata tekrarı | `_inspect_and_verify_header`, `_decode_first_frame` ve `_resolution_exceeded_error` yardımcılarına bölündü | `backend/app/validators.py` |
| Klasik bölge ve kişi kutusu `<canvas>` çizim tekrarı | Ortak `prepareImageCanvas` ve `drawLabeledBox` yardımcılarında birleştirildi | `frontend/app.js` |
| Büyük dosyalarda erken red ve yanıt korelasyonu | `POST /api/analyze` için `Content-Length` erken `413` ön kontrolü ve `X-Analysis-Id` başlığı eklendi | `backend/app/main.py` |
| SonarQube tarama ve temiz kurulum kılavuzu | `sonar-project.properties` ve bu kurulum/kalite dokümanı oluşturuldu | `sonar-project.properties`, `docs/k1-setup-and-quality.md` |
