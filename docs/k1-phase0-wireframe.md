# K1 – Faz 0 UI/UX Wireframe Taslağı (`P0-K1`)

> **Not:** Bu belge Faz 0 tasarım taslağıdır. Etkileşimli uygulama kodu Faz 1'de (`P1-K1`) geliştirilecektir. Görsel statik önizleme için [k1-wireframe.html](k1-wireframe.html) dosyasını tarayıcıda açabilirsiniz.

## 1. Tasarım İlkeleri ([01-gereksinimler.md](01-gereksinimler.md) ve [AGENTS.md](../AGENTS.md))
- **Tek yükleme ekranı:** Kullanıcı tek sayfada dosya seçer/sürükler, önizlemeyi görür ve analizi başlatır.
- **GIF politikası şeffaflığı:** GIF dosyası seçildiğinde ve sonuç ekranında *"GIF görüntülerde yalnızca ilk kare (kare 0) analiz edilir"* uyarısı açıkça görünür.
- **Kesin kanıt yokluğu ilkesi:** Skorlar "kesin gerçek" / "kesin sahte" biçiminde mutlak yeşil/kırmızı hüküm rengiyle gösterilmez; nötr bilgi/uyarı tonları ve metin açıklaması zorunludur.
- **Belirsizlik ve hata izolasyonu:** Bir modül `error` veya `unavailable` dönerse diğer modül kartları normal biçimde görüntülenir.
- **Yaş ve gizlilik uyarısı:** Kişi kutuları geçici sıra numarasıyla (`#1`, `#2`, ...) işaretlenir (kimlik tespiti yoktur); yaş tahmininin yaklaşık olduğu ve erişim/hukuki karar için kullanılamayacağı belirtilir.
- **Duyarlı (Responsive) düzen:** Bootstrap 5 grid (`col-12 col-lg-6`) ile masaüstü (2 sütunlu sonuç kartları) ve mobil (tek sütunlu akış) uyumlu.

---

## 2. Ekran Akışı

```mermaid
flowchart LR
    A["1. Yükleme Alanı<br/>(JPEG / PNG / GIF, <=10MB, <=20MP)"] --> B{"İstemci/API<br/>Doğrulama"}
    B -- "400 / 413 / 415 / 500" --> C["Anlaşılır Hata Banner'ı<br/>(Yeniden Yükleme)"]
    B -- "Geçerli" --> D["Önizleme + GIF İlk Kare Uyarısı<br/>+ Analizi Başlat"]
    D --> E["Yükleniyor Durumu<br/>(İlerleme Göstergesi)"]
    E --> F["4 Bölümlü Sonuç Ekranı<br/>(Klasik | AI Modelleri | Metadata | Kişi & Yaş)"]
```

---

## 3. Masaüstü Wireframe Yerleşimi

```text
+----------------------------------------------------------------------------------+
| [HEADER] Görüntü Doğrulama ve Yaş Tahmini  |  Durum: Servis Hazır (GET /health)  |
| Alt uyarı: Sonuçlar kesin gerçeklik, kimlik veya yaş kanıtı değildir.            |
+----------------------------------------------------------------------------------+
| [YÜKLEME & ÖNİZLEME PANELİ]                                                      |
| +----------------------------------+  +----------------------------------------+ |
| | Sürükle-Bırak veya Dosya Seç     |  | Görüntü Önizleme                       | |
| | İzinli: JPEG, PNG, GIF           |  | [ 640x480 • JPEG • 124 KB ]            | |
| | Sınır: 10 MB • 20 MP             |  | (GIF ise sarı bilgi bandı: Yalnız ilk  | |
| | [Dosya Seç]   [Analizi Başlat]   |  |  kare analiz edilir.)                  | |
| +----------------------------------+  +----------------------------------------+ |
| (Hata 400/413/415/500 veya İşleniyor spinner alanı burada belirir)               |
+----------------------------------------------------------------------------------+
| [GENEL UYARILAR BANDI]                                                           |
| • Analiz ID: #...  • Modül bazlı hata/belirsizlik notları                        |
+----------------------------------------------------------------------------------+
| [BÖLÜM 1: KLASİK SAHTECİLİK (US-02)]   | [BÖLÜM 2: AI MODELLERİ (US-03)]         |
| Durum etiketi: ok / uncertain / error  | +-------------------------------------+ |
| Algoritma: ORB / SIFT                  | | Model A (örn. CNN)  [Durum]         | |
| Eşleşme kanıtı & işaretli bölge özeti  | | Skor: 0.xx | Etiket | Eşik / Kapsam | |
| (Yetersiz özellikte belirsiz açıklama) | +-------------------------------------+ |
|                                        | +-------------------------------------+ |
|                                        | | Model B (örn. ViT)  [Durum]         | |
|                                        | | Skor: 0.xx | Etiket | Eşik / Kapsam | |
|                                        | +-------------------------------------+ |
|                                        | (Bir model hata verirse diğeri görünür)|
+----------------------------------------+-----------------------------------------+
| [BÖLÜM 3: DOSYA METADATA (US-04)]      | [BÖLÜM 4: KİŞİ SAYISI & YAŞ (US-05/06)] |
| Durum: Bulundu / Bulunamadı / Okunamadı| Kişi sayısı: N (hata ise: Hesaplanamadı)|
| Tablo: Kaynak | Alan | Değer | AI?     | [Numaralı Kutu Çizimli Görüntü (#1,#2)] |
| Not: "Etiket bulunamadı" gerçeklik     | Kişi #1 | Güven: 0.91 | Yaş: ~28 (24-32)|
| kanıtı değildir.                       | Kişi #2 | Güven: 0.84 | Yüz yok/Tahmin  |
|                                        |         |             | gösterilmez     |
+----------------------------------------------------------------------------------+
| [FOOTER] Görüntüler varsayılan olarak saklanmaz ve dış servise gönderilmez.      |
+----------------------------------------------------------------------------------+
```

---

## 4. Durum ve Etkileşim Matrisi

| UI Durumu | Tetikleyici | Görsel Davranış |
|---|---|---|
| Boş / Başlangıç | Sayfa açılışı | Yükleme kutusu aktif, sonuç alanı gizli/placeholder, analiz butonu pasif |
| Dosya Seçildi | Geçerli önizleme | Küçük resim, boyut/çözünürlük özeti; GIF ise ilk kare uyarısı; analiz butonu aktif |
| Yükleniyor | `POST /api/analyze` | Spinner + buton kilitli + *"Görüntü analiz ediliyor..."* bilgisi |
| İstemci/Sunucu Hatası | `400`, `413`, `415`, `500` | Anlaşılır Türkçe mesaj (bozuk dosya, 10 MB / 20 MP aşımı, desteklenmeyen format, sistem hatası) |
| Kısmi Başarı | Bir modül `error`/`unavailable` | Başarılı modüller tam gösterilir; hatalı modül kartında izole hata/belirsizlik bilgisi verilir |
| Sıfır Kişi vs Hata | `person_count: 0` vs `null` | `0`: *"Tespit edilen kişi sayısı: 0"*; `null`: *"Kişi tespiti yapılamadı"* |
| Yüz Görünmüyor | `age_estimate: null` | Kişi kutusu numaralanır, yaş hücresinde *"Yüz görünmüyor / tahmin yok"* yazar |
