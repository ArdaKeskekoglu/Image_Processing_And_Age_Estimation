# Gereksinimler

## 1. Amaç ve kapsam

Kullanıcı tarafından yüklenen görüntülerde klasik ve yapay zekâ tabanlı sahtecilik belirtilerini incelemek, dosya metadata bilgilerini kontrol etmek, kişi sayısını tespit etmek ve görünür yüzler için yaklaşık yaş tahmini sunmak. Sistem sonuçları kesin kimlik, gerçek yaş veya görüntünün gerçekliğine ilişkin kanıt olarak sunmaz.

## 2. Kaynak ve değerlendirme


| İster | Kapsam | Puan |
| --- | --- | --- |
| US-01 | GIF, JPEG ve diğer görüntü formatları | 10 |
| US-02 | SIFT / SURF / AKAZE / ORB ile sahtecilik | 10 |
| US-03 | En az iki AI algoritmasıyla sahtecilik | 10 |
| US-04 | Dosya yapısında AI etiketi kontrolü | 10 |
| US-05 | Kişi sayısı | 10 |
| US-06 | Kişilerin yaş tahmini | 10 |
| Ek kriterler | Şartname 3; TaskBoard 2; UI/UX 2; STD 3; White Box 5; kalite 5 | 20 |


Kaynak: öğretim elemanının “Proje II.docx” belgesi, s. 1–2. Toplam 80 puan; kalan 20 puan açıklanmamıştır. Aşağıdaki teknoloji, süre, eşik ve tasarım kararları ekip önerisidir; öğretim elemanı tarafından verilmiş zorunluluklar değildir.

## 5. Gereksinimler ve kabul kriterleri


| ID / Sahip | Önerilen kabul kriteri |
| --- | --- |
| US-01 / K1 | Geçerli JPEG, PNG, GIF yüklenir; bozuk, aşırı büyük ve desteklenmeyen dosya anlaşılır hata verir. GIF ilk kare politikası görünür. |
| US-02 / K2 | Seçilen algoritmanın adı ve eşleşme kanıtı gösterilir; kopyala-yapıştır örneğinde işaretlenen bölge raporlanır; yetersiz özellik varsa belirsiz sonuç. |
| US-03 / K2 | İki bağımsız model aynı görüntü için ayrı skor/etiket üretir. Model hatası diğer sonucu gizlemez. Kapsam, eşik ve test verileri raporlanır. |
| US-04 / K1 | AI etiketi içeren fixture için alan ve değer gösterilir. Etiketsiz veya okunamayan metadata ayrı durumlar olarak gösterilir. |
| US-05 / K3 | Kişisiz, tek kişili ve çok kişili kontrollü örneklerde kişi kutuları ve sayısı üretilir; düşük güvenli tespitler eşik altında tutulur. |
| US-06 / K3 | Her görünür yüz için kişi kimliği (geçici sıra no) ve yaklaşık yaş/aralık verilir. Yüz yoksa veya eşleşme belirsizse tahmin gösterilmez. |


## Ortak API sözleşmesi

POST /api/analyze (multipart, file). GET /health (servis durumu). Sonuç alanları: analysis_id, image_info, metadata {status, findings}, classical {status, findings}, ai_models [{name, status, score, label}], persons [{id, bbox, detection_score, age_estimate, age_status}], person_count, warnings. Koordinatlar orijinal görüntü piksel uzayında; yaş tahmini null olabilir. Durumlar: ok, uncertain, unavailable, error. 400 bozuk dosya; 413 limit; 415 format; 500 beklenmeyen sistem hatası. Geçerli görüntüde bir modül başarısızsa diğer sonuçlar korunur.

## UI/UX tasarımı

Tek yükleme ekranı, önizleme, analiz başlatma, işlem durumu, sonuç ekranında dört bölüm: klasik sahtecilik, AI modelleri, metadata, kişi/yaş. Kişi kutuları numaralanır. Figma veya benzeri araçla wireframe; Bootstrap ile mobil uyumlu arayüz. Skorlar kesin hüküm olarak renklenmez; metin açıklaması bulunur.
