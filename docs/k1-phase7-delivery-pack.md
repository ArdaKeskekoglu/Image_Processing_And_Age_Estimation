# K1 – Faz 7 Teslim Paketi, TaskBoard ve Sunum Rehberi (`P7-K1`)

> **Amaç:** [docs/04-faz-plani.md](04-faz-plani.md) (Faz 7) ve [docs/05-test-ve-kalite.md](05-test-ve-kalite.md) (Teslim kontrolü) maddelerini tek noktada toplar; K1'in hazır çıktıları ile K2/K3 ve ortak ekip kapanış adımlarını şeffaf biçimde ayırır.

---

## 1. Teslim Kontrol Listesi ([05-test-ve-kalite.md](05-test-ve-kalite.md))

| Teslim Kalemi | Sorumlu | K1 Durumu | Kanıt / Konum |
|---|---|---|---|
| Kurulum ve çalıştırma rehberi | K1 | **Hazır** (ana `README.md` ekip onayı bekliyor) | [k1-setup-and-quality.md](k1-setup-and-quality.md) + Bölüm 4'teki `README` özeti |
| Bağımlılık ve model lisans listesi | K1 + K2 + K3 | **K1 Hazır** (K2/K3 modelleri bekliyor) | [k1-phase7-licenses.md](k1-phase7-licenses.md) |
| Şartname ve ekleri | K1 + Ekip | **Taslak** (teslim tarihi ve 3 imza bekliyor) | [02-ekip-ve-sartname.md](02-ekip-ve-sartname.md), [k1-phase0-proposals.md](k1-phase0-proposals.md) |
| Teknik mimari ve API sözleşmesi | K1 | **Hazır** | [k1-phase7-architecture.md](k1-phase7-architecture.md), `backend/schemas/` |
| GitHub TaskBoard ekran görüntüsü | K1 (Web) | **Manuel Web Adımı Bekliyor** | GitHub Projects (`Backlog → Done`, `P0-K1..P7-K3`) |
| Wireframe ve uygulama arayüzü | K1 | **Hazır** | [k1-phase0-wireframe.md](k1-phase0-wireframe.md), [k1-wireframe.html](k1-wireframe.html), `frontend/` |
| 6 US demo kanıtı | K1 (`US-01/04`), K2 (`US-02/03`), K3 (`US-05/06`) | **US-01 & US-04 Hazır** (K2/K3 bekliyor) | Canlı uygulama (`http://127.0.0.1:8000/`) + Bölüm 5 demo senaryosu |
| STD ve gerçek test sonuçları | K3 birleştirir (K1: `T01–T04`, `T09`) | **K1 Hazır (`5/5 Pass`)** | [k1-phase5-std-report.md](k1-phase5-std-report.md) |
| White-Box kodları ve test çıktısı | K1 + K2 + K3 | **K1 Hazır (`%99` kapsam)** | `tests/unit/`, `tests/contract/`, `tests/api/` |
| Selenium UI / Black-Box kanıtı | K1 | **Hazır (`7/7 Pass`, Headless Chrome)** | `tests/e2e/test_selenium_ui.py` |
| SonarQube yapılandırma ve ekranı | K1 (config) + K3 (tarama/ekran) | **Config & `coverage.xml` Hazır** (tarama K3) | [sonar-project.properties](../sonar-project.properties) |
| Model değerlendirme raporu | K2 + K3 | **K2/K3 Bekliyor** | K2/K3 teslimatında eklenecek |
| Temiz ortam kurulumu & paketleme kontrolü | K1 | **Hazır** | `scripts/verify_release.py`, `pyproject.toml`, `requirements.txt` |
| Ortak prova, PR merge ve `v1.0.0` sürüm etiketi | K1 + K2 + K3 | **Ekip Onayı Bekliyor** | Üç üye onayı + GitHub tag |

---

## 2. K1 TaskBoard Kart Kapanış Özeti (`P0-K1` – `P7-K1`)

GitHub Projects panosunda (`Backlog → Ready → In progress → Review → Test → Done`) K1 kartlarının yerel çalışma durumu (PR incelemesi ve üç üyenin ortak faz onayı sonrası `Done` sütununa taşınacaktır):

| Issue | Faz | Yerel Dal | Durum (Yerel) | Kanıt |
|---|---|---|---|---|
| `P0-K1` | Faz 0 | `feature/k1-p0-setup` | İnceleme/PR bekliyor | `backend/schemas/`, wireframe, 13 kontrat testi |
| `P1-K1` | Faz 1 | `feature/k1-us01-upload` | İnceleme/PR bekliyor | `validators.py`, `main.py`, `frontend/`, 33 test |
| `P2-K1` | Faz 2 | `feature/k1-us04-metadata` | İnceleme/PR bekliyor | `metadata.py` (`EXIF/PNG/GIF/XMP/C2PA`), 46 test |
| `P3-K1` | Faz 3 | `feature/k1-p3-integration` | İnceleme/PR bekliyor | `registry.py`, `GET /api/modules`, 4 bölümlü UI, 54 test |
| `P4-K1` | Faz 4 | `feature/k1-p4-resilience-ui` | İnceleme/PR bekliyor | Modül timeout, gizlilik başlıkları, iptal/tekrar dene, 64 test |
| `P5-K1` | Faz 5 | `feature/k1-p5-testing` | İnceleme/PR bekliyor | White-Box + STD `T01–T04`/`T09` + 7 Chrome Selenium E2E, 82 test (`%99`) |
| `P6-K1` | Faz 6 | `feature/k1-p6-quality-docs` | İnceleme/PR bekliyor | Duplikasyon giderme, `Content-Length` `413`, `sonar-project.properties`, kurulum kılavuzu |
| `P7-K1` | Faz 7 | `feature/k1-p7-release` | İnceleme/PR bekliyor | Mimari, lisans, teslim paketi, `verify_release.py`, final regresyon |

---

## 3. Şartname ([02-ekip-ve-sartname.md](02-ekip-ve-sartname.md)) Kapanış Kontrolü
Üç üyenin ortak teslim öncesi tamamlayacağı kalan 3 alan:
1. `[öğretim elemanının tarihi]` yerine kesin teslim tarihini yazmak.
2. `K1 [Yusuf arda]` yazımını büyük harfle netleştirmek ve K1/K2/K3 onay imzalarını eklemek.
3. [docs/07-kararlar.md](07-kararlar.md) `D01–D12` satırlarının son karar ve tarihlerini işlemek.

---

## 4. Ana `README.md` İçin Hazır Teslim Özeti (Ekip Onayıyla Aktarılabilir)

```markdown
## Kurulum ve Çalıştırma
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

## Doğrulama ve Testler
python scripts/verify_release.py
python -m pytest -v --cov=backend --cov-report=term-missing --cov-report=xml
```

---

## 5. K1 Canlı Demo Sunum Senaryosu (5 Dakika)
1. **Sağlık & Modül Şeridi (30 sn):** `http://127.0.0.1:8000/` açılır; üstte `GET /health: ok` ve 5 modülün canlı `Hazır (Gerçek)` / `Mock (Bağlı değil)` durumu gösterilir.
2. **`US-01` Geçerli JPEG ve Hareketli GIF (`T01`, `T02` — 1 dk):** JPEG yüklenir -> önizleme ve 4 sonuç kartı açılır; ardından hareketli GIF seçilip **GIF ilk kare uyarısı** (`#gifNotice`) ve API `frame_analyzed: 0` çıktısı gösterilir.
3. **`US-01` Hata Yönetimi (`T03`, `T04` — 1 dk):** Sahte `.jpg` (metin dosyası) veya bozuk JPEG ile `400 INVALID_IMAGE` banner'ı; sınır üstü dosya ile `413` uyarısı gösterilir.
4. **`US-04` Metadata & AI Etiketi (`T09` — 1.5 dk):** AI etiketli PNG (`found` — vurgulu satır), etiketsiz temiz JPEG (`not_found` — *"gerçeklik kanıtı değildir"* uyarısı) ve bozuk XMP PNG (`unreadable` — izole hata, diğer modüller korunur) sırayla gösterilir.
5. **Duyarlı UI, Swagger ve Test Kanıtı (1 dk):** Tarayıcı geliştirici araçlarında mobil görünüm (`375px`), katlanabilir Ham JSON paneli, `http://127.0.0.1:8000/docs` Swagger arayüzü ve `python -m pytest -v --cov=backend` çıktısı sunulur.
