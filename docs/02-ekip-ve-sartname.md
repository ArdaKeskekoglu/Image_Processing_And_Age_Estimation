# Yazılım Şartnamesi, Proje Sözleşmesi ve Ekip Organizasyonu

## 1. Proje Künyesi

| Alan | Değer |
| --- | --- |
| **Proje Adı** | Görüntü İşleme ile Yaş Tahmini ve Görsel Doğrulama Sistemi |
| **Kapsam** | US-01 – US-06 (Görüntü doğrulama, klasik & AI sahtecilik analizi, metadata AI etiketi, kişi sayımı ve yaş tahmini) |
| **Kaynak Kod Deposu** | https://github.com/ArdaKeskekoglu/Image_Processing_And_Age_Estimation |
| **Sözleşme / Teslim Tarihi** | **24.12.2026** |
| **Durum** | Ekip Tarafından Onaylanmış Nihai Şartname |

---

## 2. Taraflar ve Ekip Organizasyonu

| Rol | Ad Soyad | Kalıcı Sorumluluklar | İkincil Görevler |
| --- | --- | --- | --- |
| **K1 – Uygulama ve Entegrasyon** | **Yusuf Arda Kaya** | US-01, US-04; web arayüzü (UI/UX), FastAPI çekirdeği, dosya doğrulama, GIF ilk kare politikası, metadata/AI etiketi analizi, ortak entegrasyon | Şartname, TaskBoard, mimari dokümantasyon, Selenium E2E testleri |
| **K2 – Görüntü Sahteciliği** | **Arda Keşkekoğlu** | US-02 (OpenCV SIFT + RANSAC copy-move), US-03 (bağımsız 2 AI modeli: ConvNeXT-Tiny CNN + NYUAD ViT), pilot veri değerlendirme | Algoritma karşılaştırma, White-Box/STD testleri ve kalite raporu |
| **K3 – Kişi Tespiti ve Yaş Tahmini** | **Ömer Berat Kaygısız** | US-05 (YOLOv8n kişi tespiti/sayımı), US-06 (YuNet yüz tespiti + ViT / ONNX yaş tahmini), kişi-yüz eşleştirme | STD koordinasyonu, kalite analizi ve K3 testleri |

---

## 3. Çalışma Kuralları ve Değişiklik Yönetimi

1. **Modüler Sorumluluk:** Her ekip üyesi kendi modülünün kaynak kodundan, birim/White-Box testlerinden, teknik belgelerinden ve demo senaryolarından sorumludur.
2. **Git ve İnceleme Akışı:** `main` dalı korumalıdır. Geliştirmeler özellik dalları (`feature/*`) üzerinden yürütülür; birleştirme işlemleri Pull Request ve en az bir ekip arkadaşının incelemesi ile yapılır.
3. **Görev Takibi (TaskBoard):** İş kalemleri `Backlog → Ready → In Progress → Review → Test → Done` akışıyla takip edilir; her kartta US kodu, sorumlu, kabul ölçütü ve test kanıtı yer alır.
4. **Değişiklik Yönetimi:** Ortak API sözleşmesi, Pydantic şemaları, bağımlılık listesi ve kapsam değişiklikleri üç üyenin ortak onayı ile şartnameye ve TaskBoard'a işlenir.

---

## 4. Proje Sözleşmesi — Kapsam, Kısıtlar ve Kabul Ölçütleri

### 4.1. Fonksiyonel Kapsam
Taraflar, **24.12.2026** teslim tarihine kadar aşağıdaki altı kullanıcı hikayesini ve bunlara ait doküman, test ve kalite çıktılarını eksiksiz teslim etmeyi taahhüt eder:
- **US-01:** JPEG, PNG ve GIF (animasyonlu GIF'lerde ilk kare politikası dahil) dosyalarının içerikten doğrulanarak sisteme alınması.
- **US-02:** Klasik bilgisayarlı görü algoritması (**SIFT** + geometrik doğrulama) ile copy-move sahteciliği tespiti.
- **US-03:** En az iki bağımsız yapay zekâ modeli (**ConvNeXT-Tiny CNN** ve **NYUAD ViT**) ile görsel sahtecilik analizi.
- **US-04:** Dosya yapısından (EXIF, XMP, IPTC, PNG chunks, GIF comment) AI etiketi / metadata incelemesi.
- **US-05:** Görüntüdeki kişilerin tespiti ve sayımı (**YOLOv8n**).
- **US-06:** Tespit edilen kişilerin görünür yüzlerinden yaklaşık yaş ve yaş aralığı tahmini (**YuNet** + **ViT / ONNX**).

### 4.2. Gizlilik, Güvenlik ve Etik Kısıtlar
- Yüklenen görüntüler varsayılan olarak diske veya veritabanına kaydedilmez; işlem bellek içi yürütülür ve kullanıcı görüntüleri harici üçüncü taraf servislere gönderilmez.
- Kimlik tespiti (yüz tanıma) yapılmaz; yaş tahmini erişim kontrolü veya hukuki karar amaçlı kullanılmaz.
- AI metadata etiketi yokluğu gerçeklik kanıtı değildir; tüm klasik ve AI analiz çıktıları belirsizlik payı ile birlikte sunulur.
- Kişisel fotoğraflar, sır/anahtar dosyaları ve büyük model ağırlıkları Git deposuna eklenmez.

### 4.3. Teslim ve Kabul Ölçütleri
- US-01 – US-06 senaryolarının canlı web arayüzü ve REST API üzerinden çalışması.
- En az 5 STD senaryosunun (projede **T01–T12**, 12 senaryo) çalıştırılıp belgelenmesi.
- En az 3 White-Box / Selenium testinin (projede **7 Selenium E2E + 188 pytest birim/API/White-Box testi**) başarıyla geçmesi.
- Yazılım kalite analizinin (SonarQube veya Source Monitor çıktısı) sunulması ve bilinen teknik sınırlılıkların açıkça raporlanması.

---

## 5. Ekler (Sözleşmenin Ayrılmaz Parçaları)

Aşağıdaki belgeler bu Yazılım Şartnamesi ve Sözleşmesinin resmi ekleridir:

| Ek No | Belge Adı | Repo Konumu |
| --- | --- | --- |
| **Ek-1** | Gereksinimler ve Kullanıcı Hikayeleri Tablosu (US-01 – US-06) | [docs/01-gereksinimler.md](01-gereksinimler.md) |
| **Ek-2** | Teknik Mimari, Tasarım Kalıpları ve Ortak API Sözleşmesi | [docs/03-teknik-mimari.md](03-teknik-mimari.md), [docs/10-api-sozlesmesi.md](10-api-sozlesmesi.md) |
| **Ek-3** | Faz Planı, Görev Kartları ve Karar Kayıtları | [docs/04-faz-plani.md](04-faz-plani.md), [docs/08-gorev-kartlari.md](08-gorev-kartlari.md), [docs/07-kararlar.md](07-kararlar.md) |
| **Ek-4** | Test Planı ve STD Uygulama Kayıtları (T01 – T12) | [docs/05-test-ve-kalite.md](05-test-ve-kalite.md), [docs/11-std-kayit.md](11-std-kayit.md) |
| **Ek-5** | Yazılım Kalite, Model Değerlendirme ve Teslim Raporları | [docs/k1-phase7-delivery-pack.md](k1-phase7-delivery-pack.md), [docs/k2-phase6-quality-report.md](k2-phase6-quality-report.md), [docs/k2-phase7-delivery-and-demo.md](k2-phase7-delivery-and-demo.md), [sonar-project.properties](../sonar-project.properties) |

---

## 6. Onay ve İmzalar

İşbu Yazılım Şartnamesi ve ekleri ekip üyeleri tarafından okunmuş, kapsam ve sorumluluk dağılımı kabul edilmiştir.

| Rol | Ad Soyad | Tarih | İmza |
| --- | --- | --- | --- |
| **K1 – Uygulama ve Entegrasyon** | Yusuf Arda Kaya | 24.12.2026 | ________________________ |
| **K2 – Görüntü Sahteciliği** | Arda Keşkekoğlu | 24.12.2026 | ________________________ |
| **K3 – Kişi Tespiti ve Yaş Tahmini** | Ömer Berat Kaygısız | 24.12.2026 | ________________________ |
