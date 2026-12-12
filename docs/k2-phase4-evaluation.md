# K2 – Faz 4 (Aşama A) Bağımsız AI Model Pilot Değerlendirme Raporu (`P4-K2`)

> **Kapsam & Bilimsel Dürüstlük Notu:**
> - Bu çalışma **80 görüntülük kontrollü bir pilot değerlendirmedir** (40 kalibrasyon + 40 ayrı nihai test). Sonuçlar tüm gerçek dünya görsellerine genelleştirilemez.
> - **Model doğruluğu** (aşağıdaki metrikler) ile **kod kapsamı** (`backend/forgery` `%95`) ayrı kavramlardır ve birbirine karıştırılmamıştır.
> - İki modelin skorları **birleştirilmemiştir**; belirsiz sonuçlar ve zayıf performans bulguları gizlenmeden raporlanmıştır.
> - Otomatik `ServiceRegistry` entegrasyonu henüz açılmadığından Faz 4 henüz tamamen tamamlandı (`Done`) olarak işaretlenmemiştir.

---

## 1. Pilot Değerlendirme Veri Seti ve Tekrarlanabilirlik

- **Kaynak:** [Parveshiiii/AI-vs-Real](https://huggingface.co/datasets/Parveshiiii/AI-vs-Real)
- **Sabitlenen Revision (`sha`):** `bce7ac5b95c36c5013389341b94c75aa44882165`
- **Lisans:** **MIT** (`license: mit`)
- **Saklama Konumu:** Yalnızca repo dışı yerel önbellek (`C:\Users\keske\.cache\k2_eval_dataset\`, toplam **7.95 MB**); repoya hiçbir görüntü eklenmemiştir.
- **Örneklem Seçimi & Tekilleştirme:**
  - Sabit `random.Random(2026)` seed ile 11 farklı offset aralığından dengeli seçim yapıldı.
  - **Sınıflar:** `0` = AI-generated (40 görüntü), `1` = Real (40 görüntü).
  - **Örtüşmeme & Benzerlik Kontrolü:** SHA-256 tam eşleşme + 8×8 algısal hash (dHash, Hamming mesafesi ≤ 5) filtresi uygulandı (`near_dups_skipped = 1`). Kalibrasyon ve nihai test grupları arasındaki minimum çapraz dHash Hamming mesafesi **`6`** olarak doğrulandı (aynı veya çok benzer görüntü yok).
  - **Ayrık Bölünme:**
    - **Kalibrasyon Grubu (yalnızca eşik seçimi):** 20 AI + 20 Gerçek = **40 görüntü**
    - **Nihai Tarafsız Test Grubu (yalnızca ölçüm + JPEG/resize dayanıklılık):** 20 AI + 20 Gerçek = **40 görüntü**
  - Tüm `row_idx`, SHA-256 ve dHash kayıtları repo dışı `C:\Users\keske\.cache\k2_eval_dataset\manifest.json` dosyasında saklanmaktadır.

---

## 2. Kalibrasyon ve Nihai Tarafsız Test Sonuçları (Ayrı Ayrı)

Pozitif sınıf = `AI-generated (1)`, Negatif sınıf = `Real (0)`. Tüm çıkarımlar tamamen çevrimdışı (`HF_HUB_OFFLINE=1`, CPU `torch==2.15.0+cpu`) gerçekleştirilmiştir.

### 2.1. Model B — `vit_nyuad_ai_detector` (NYUAD ViT, `b0a2e665`)

| Değerlendirme Aşaması | Eşik (Belirsiz Bant) | TP | FP | TN | FN | Accuracy | Precision | Recall | F1-score | Belirsiz Oranı |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kalibrasyon (40 görüntü)** | `0.50` (`0.35–0.65`) | 18 | 5 | 15 | 2 | **0.8250** | 0.7826 | 0.9000 | **0.8372** | `5.0%` (2/40) |
| **Nihai Test — Orijinal (40 görüntü)** | `0.50` (`0.35–0.65`) | **17** | **7** | **13** | **3** | **0.7500** | **0.7083** | **0.8500** | **0.7727** | `5.0%` (2/40) |
| **Nihai Test — JPEG Q=70** | `0.50` (`0.35–0.65`) | 17 | 7 | 13 | 3 | **0.7500** | 0.7083 | 0.8500 | **0.7727** | `2.5%` (1/40) |
| **Nihai Test — 0.5× Resize** | `0.50` (`0.35–0.65`) | 17 | 7 | 13 | 3 | **0.7500** | 0.7083 | 0.8500 | **0.7727** | `7.5%` (3/40) |

- **Nihai Test Skor Ortalamaları:** AI = `0.8652` | Gerçek = `0.3542` (belirgin ayrım).
- **Dayanıklılık (Ortalama Mutlak Skor Kayması):** JPEG Q=70 → `|Δ| = 0.0039` | 0.5× Resize → `|Δ| = 0.0194` (çok kararlı).
- **Hata Analizi:**
  - **Yanlış Pozitifler (FP=7):** Özellikle `1008×1565`, `1242×1925`, `996×1206` yüksek kontrastlı/stüdyo tarzı portre ve `178×218` düşük çözünürlüklü gerçek fotoğraflarda yüksek skor (`0.97–0.99`, `row_idx: 12523, 1251, 9552, 9521, 8030, 8022, 1233`).
  - **Yanlış Negatifler (FN=3):** `1024×1024` yüksek kaliteli AI görsellerinde (`row_idx: 7042 [0.4214 - belirsiz bant], 7024 [0.0034], 4017 [0.0012]`) modelin eğitim kapsamı dışındaki (yeni jeneratör) üretimleri kaçırdığı gözlenmiştir.

### 2.2. Model A — `convnext_ai_detector` (ConvNeXt-Tiny CNN, `bb63f4c0`)

| Değerlendirme Aşaması | Eşik (Belirsiz Bant) | TP | FP | TN | FN | Accuracy | Precision | Recall | F1-score | Belirsiz Oranı |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kalibrasyon (40 görüntü)** | `0.45` (`0.30–0.60`) | 19 | 9 | 11 | 1 | **0.7500** | 0.6786 | 0.9500 | **0.7917** | `45.0%` (18/40) |
| **Nihai Test — Varsayılan `0.50`** | `0.50` (`0.35–0.65`) | **10** | **7** | **13** | **10** | **0.5750** | **0.5882** | **0.5000** | **0.5405** | **`47.5%`** (19/40) |
| **Nihai Test — Kalibre `0.45`** | `0.45` (`0.30–0.60`) | **10** | **9** | **11** | **10** | **0.5250** | **0.5263** | **0.5000** | **0.5128** | **`47.5%`** (19/40) |
| **Nihai Test — JPEG Q=70 (`0.45`)** | `0.45` (`0.30–0.60`) | 10 | 8 | 12 | 10 | 0.5500 | 0.5556 | 0.5000 | 0.5263 | `52.5%` (21/40) |
| **Nihai Test — 0.5× Resize (`0.45`)** | `0.45` (`0.30–0.60`) | 9 | 13 | 7 | 11 | **0.4000** | 0.4091 | 0.4500 | **0.4286** | `45.0%` (18/40) |

- **Nihai Test Skor Ortalamaları:** AI = `0.5026` | Gerçek = `0.4534` (zayıf ayrım).
- **Dayanıklılık:** JPEG Q=70 → `|Δ| = 0.0163` | 0.5× Resize → `|Δ| = 0.0569` (**Accuracy `%52.5 → %40.0` ciddi düşüş**).
- **Kritik Bulgu ve Açık Risk Doğrulaması:**
  - Faz 0'da açık risk olarak kaydedilen *"eğitim veri seti belirsizliği (`unknown dataset`)"* bu pilot değerlendirmede **somut olarak doğrulandı**.
  - Kalibrasyon setindeki `0.45` eşiği nihai testte genelleşmedi (`F1: 0.7917 → 0.5128`); özellikle `1024×1024` AI görsellerinde (`row_idx: 4007, 4038, 4040, 7042, 4043, 7054, 4012, 7024`) skorlar `0.19–0.43` aralığına düşerek yüksek yanlış negatif (FN=10) ve **`%47.5` belirsiz bant oranı** üretti.
  - **Öneri:** `convnext_ai_detector` için karar eşiği `0.45`'e düşürülmemeli, **`0.50` (belirsiz bant `0.35–0.65`)** olarak korunmalı ve arayüzdeki `score_meaning` açıklamasında bu dağılım kayması riski açık tutulmalıdır. İleride eğitim veri seti bilinen daha güçlü bir CNN adayıyla Strategy arayüzü üzerinden değiştirilmesi önerilir.

---

## 3. Faz 3 Sentetik Testlerindeki Skor Farklılığının Teknik Açıklaması

Faz 3'te prosedürel sentetik grafiklerde (`nat_jpeg`, `syn_png`) `convnext_ai_detector` `0.68–0.72` verirken `vit_nyuad_ai_detector` `0.0015–0.0018` üretmişti. Pilot değerlendirme bu farkın nedenini doğruladı:
- **`vit_nyuad_ai_detector`:** DALL-E / Stable Diffusion üretimi görsellere özgü diffusion/semantik izlere duyarlıdır; gerçek AI görsellerinde ortalama `0.8652` verirken basit prosedürel grafiklerde diffusion artefaktı görmediği için `~0.0015` döndürmektedir.
- **`convnext_ai_detector`:** Eğitim dağılımı belirsiz olduğundan dağılım dışı görsellerde (hem prosedürel grafiklerde hem yeni `1024×1024` AI görsellerinde) zayıf ayrımlı orta-üst bant (`0.45–0.72`) skorlarına yığılmaktadır.

---

## 4. Performans ve 30 sn Modül Timeout Uyumluluğu (CPU)

| Model | Soğuk Yükleme | İlk Çıkarım | Ort. Sıcak Çıkarım | Maks. Sıcak Çıkarım | 4 Eşzamanlı İstek (Toplam) | `load_count` | 30 sn Timeout Uyumu |
|---|---:|---:|---:|---:|---:|---:|---|
| **`convnext_ai_detector`** | `10.681s` *(ilk `torch`/`transformers` import dahil)* | `0.098s` | `0.067s` | `0.180s` | `0.253s` | `1` | **UYUMLU** |
| **`vit_nyuad_ai_detector`** | `0.615s` | `0.322s` | `0.218s` | `0.295s` | `0.741s` | `1` | **UYUMLU** |

- İki modelin 4 eşzamanlı istek altında toplam çıkarım süresi 1 saniyenin altındadır ve thread-safe `load_count == 1` kuralı korunmuştur.
