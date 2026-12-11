# K1 – Bağımlılık ve Lisans Listesi (`P7-K1`)

Aşağıdaki Python paket sürümleri ve lisans ifadeleri çalışma ortamından `importlib.metadata` ile **2026-12-11** tarihinde doğrudan doğrulanmıştır.

---

## 1. K1 Uygulama ve Test Bağımlılıkları (`requirements.txt`)

| Paket | Sabitlenen Sürüm | Lisans (SPDX / Metadata) | Kullanım Amacı |
|---|---|---|---|
| `fastapi` | `0.136.1` | `MIT` | Web API çatısı (`GET /health`, `/api/modules`, `POST /api/analyze`) |
| `uvicorn` | `0.46.0` | `BSD-3-Clause` | ASGI uygulama sunucusu |
| `pydantic` | `2.13.3` | `MIT` | Ortak API şema doğrulama ve sözleşme modelleri |
| `pillow` | `12.2.0` | `MIT-CMU` | İçerik tabanlı görüntü doğrulama, GIF ilk kare okuma, EXIF/PNG/GIF/XMP erişimi |
| `numpy` | `2.4.6` | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` | Sayısal dizi desteği (ortak temel bağımlılık) |
| `python-multipart` | `0.0.34` | `Apache-2.0` | FastAPI `multipart/form-data` dosya yükleme desteği |
| `httpx` | `0.28.1` | `BSD-3-Clause` | FastAPI `TestClient` ve yerel canlı sunucu sağlık sorguları |
| `pytest` | `9.2.0` | `MIT` | White-Box birim, kontrat ve API test çatısı |
| `pytest-cov` | `7.1.0` | `MIT` | Kod kapsam ölçümü ve SonarQube `coverage.xml` üretimi |
| `selenium` | `4.55.0` | `Apache-2.0` | Headless Chrome/Edge uçtan uca UI/Black-Box testleri |

## 2. Arayüz (Frontend) Harici Stil Kaynağı

| Bileşen | Sürüm | Lisans | Not |
|---|---|---|---|
| Bootstrap CSS (jsDelivr CDN) | `5.3.3` | `MIT` | Çevrimdışı ortamda [frontend/styles.css](../frontend/styles.css) yerel duyarlı CSS fallback ile çalışmaya devam eder |

## 3. K2 ve K3 Model / Kütüphane Lisansları (Ekip Birleştirmesinde Doldurulacak)

> K2 (`backend/forgery`) ve K3 (`backend/person_age`) modülleri henüz repoya eklenmediği için aşağıdaki satırlar K2 ve K3 tarafından kendi lisans doğrulamalarıyla doldurulacaktır ([AGENTS.md](../AGENTS.md): *"Model kapsamı ve lisansı doğrulanmadan hazır kabul etme"*).

| Sahip | Modül / Model | Kütüphane / Ağırlık Kaynağı | Lisans | Durum |
|---|---|---|---|---|
| K2 | Klasik sahtecilik (`US-02`) | *(K2 dolduracak — ör. OpenCV ORB/SIFT)* | — | Bekliyor (`P0-K2`/`P7-K2`) |
| K2 | AI Sahtecilik Model A (`US-03`) | *(K2 dolduracak)* | — | Bekliyor (`P0-K2`/`P7-K2`) |
| K2 | AI Sahtecilik Model B (`US-03`) | *(K2 dolduracak)* | — | Bekliyor (`P0-K2`/`P7-K2`) |
| K3 | Kişi dedektörü (`US-05`) | *(K3 dolduracak — ör. YOLO)* | — | Bekliyor (`P0-K3`/`P7-K3`) |
| K3 | Yüz + Yaş modeli (`US-06`) | *(K3 dolduracak)* | — | Bekliyor (`P0-K3`/`P7-K3`) |
