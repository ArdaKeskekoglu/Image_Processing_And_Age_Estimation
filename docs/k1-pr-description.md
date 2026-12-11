## Faz / Issue / US / rol
- **Rol:** K1 – Uygulama (`Yuarda`)
- **Fazlar / Issue'lar:** Faz 0–7 (`P0-K1`, `P1-K1`, `P2-K1`, `P3-K1`, `P4-K1`, `P5-K1`, `P6-K1`, `P7-K1`)
- **İlgili US:** `US-01` (görüntü formatları, içerik doğrulama, GIF ilk kare), `US-04` (metadata ve AI etiketi durumları), ortak API sözleşmesi, merkezi modül yükleyici ve duyarlı arayüz
- **Dal:** `yuarda-branch` -> `main`

## Değişiklikler ve kapsam
- **Ortak Sözleşme ve Arayüzler (`backend/schemas/`):** Pydantic v2 `AnalysisResponse`, `HealthResponse`, `ErrorResponse` şemaları ve K1/K2/K3 Strategy arayüzleri (`interfaces.py`).
- **K1 Uygulama Çekirdeği (`backend/app/`):**
  - `config.py`: Limitler (`10 MB`, `20 MP`, `MODULE_TIMEOUT_SECONDS=30.0`), gizlilik varsayılanları (`persist_uploads=False`), sürüm `1.0.0-k1-rc1`.
  - `validators.py`: Pillow ile içerikten gerçek format ve bütünlük doğrulama (`400/413/415`) + GIF ilk kare (`frame_analyzed=0`) politikası.
  - `metadata.py`: EXIF (+ Sub-IFD), PNG text, GIF comment, XXE korumalı XMP ve C2PA belirteç ayrıştırma (`found` / `not_found` / `unreadable`).
  - `registry.py` & `mocks.py`: Tek merkezden `backend.forgery` (K2) ve `backend.person_age` (K3) keşfi; eksik modüller için açıkça etiketli mock (`unavailable`), yükleme hatasında izole `error` (`degraded`).
  - `services.py` & `main.py`: Modül bazlı zaman aşımı/sözleşme izolasyonu, erken `Content-Length` `413` ön kontrolü, `GET /`, `GET /health`, `GET /api/modules`, `POST /api/analyze`, `X-Request-Id`, `X-Analysis-Id`, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`.
- **Duyarlı Arayüz (`frontend/`):** Bootstrap 5 + çevrimdışı güvenli CSS fallback, canlı modül hazırlık şeridi, önizleme, GIF uyarısı, canlı süre + iptal (`AbortController`), tekrar deneme, 4 sonuç kartı, klasik & numaralı kişi/yüz `<canvas>` çizimi ve ham JSON inceleyici.
- **Testler, Paketleme ve Belgeler:** `tests/` (kontrat, White-Box birim, STD API, Headless Chrome Selenium E2E, paketleme), `scripts/verify_release.py`, `sonar-project.properties`, `requirements.txt`, `pyproject.toml`, `.env.example`, `docs/k1-*`, `docs/progress/K1.md`.
- **Kapsam sınırı:** Mevcut ana proje dokümanlarına (`README.md`, `AGENTS.md`, `docs/01-*`..`docs/11-*`) ve K2/K3 modül dizinlerine dokunulmamıştır.

## Testler (komut, gerçek sonuç, kanıt)
1. **Teslim hijyen ve paketleme kontrolü:**
   - Komut: `python scripts/verify_release.py`
   - Sonuç: `STATUS: PASS` (`Missing required files: 0`, `Forbidden artifacts: 0`, `Missing packages: 0`, `App import check: OK`)
2. **Tüm otomatik test paketi (White-Box + Kontrat/API STD + Selenium E2E + kapsam):**
   - Komut: `python -m pytest -v --cov=backend --cov-report=term-missing --cov-report=xml`
   - Sonuç: `85 passed, 1 warning in 7.81s` (44 White-Box birim + 34 kontrat/API + 7 gerçek Headless Chrome Selenium E2E); toplam `backend` kapsamı **%99** (`976` ifade, `10` eksik).
   - K1 STD senaryoları (`T01`, `T02`, `T03`, `T04`, `T09`): **Pass** (ayrıntı: `docs/k1-phase5-std-report.md`).
   - Çalıştırılmayanlar: K2 (`T05–T08`) ve K3 (`T10–T12`) gerçek model STD senaryoları ve SonarQube sunucu taraması K2/K3 modüllerini beklemektedir.

## Açık riskler
- K2 (`backend/forgery`) ve K3 (`backend/person_age`) modülleri henüz repoda olmadığından bu modüller arayüzde açıkça etiketli mock (`unavailable`) olarak çalışmaktadır; eklendiklerinde `ServiceRegistry` otomatik yükleyecektir.
- Python 3.14 ortamında K2/K3 ML bağımlılıklarının wheel uyumluluğu ekipçe doğrulanmalıdır (`D08`).
- Ortak belgeler (`02-ekip-ve-sartname.md`, `07-kararlar.md`, `10-api-sozlesmesi.md`, `11-std-kayit.md`, `README.md`) ve `v1.0.0` sürüm etiketi 3 üyenin ortak onayı ile güncellenmelidir.

- [x] Kabul kriterleri kontrol edildi (K1 kapsamı: US-01, US-04, API/UI/test/paketleme)
- [ ] Ortak sözleşme değişikliği varsa ekip onayı alındı (K2 ve K3 PR incelemesi bekleniyor)
- [x] Kişisel veri, sır veya model ağırlığı eklenmedi (`scripts/verify_release.py` ile doğrulandı)
- [x] İlerleme kaydı güncellendi (`docs/progress/K1.md`)
