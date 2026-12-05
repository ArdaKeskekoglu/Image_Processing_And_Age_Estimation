# Test Ve Kalite

## 8. STD – test senaryoları taslağı

Ön koşul: uygulama çalışıyor, modeller hazır, kontrollü ve izinli test dosyaları mevcut. Gerçek sonuç ve durum henüz ölçülmedi; her satır test sırasında doldurulacak. Testler öneridir, yapılmış test kanıtı değildir.


| ID / US | Girdi ve işlem | Beklenen sonuç | Sahip |
| --- | --- | --- | --- |
| T01 / 01 | JPEG yükle ve analiz et | Geçerli önizleme ve sonuç | K1 |
| T02 / 01 | PNG ve GIF yükle | PNG açılır; GIF ilk kare uyarısı | K1 |
| T03 / 01 | Bozuk JPEG / sahte uzantı | Kontrollü ret ve hata mesajı | K1 |
| T04 / 01 | Limit üstü dosya yükle | 413 / boyut uyarısı | K1 |
| T05 / 02 | Bilinen kopyalanmış bölge | İşaretli eşleşme/kanıt | K2 |
| T06 / 02 | Özelliksiz düz görüntü | Belirsiz; çökme yok | K2 |
| T07 / 03 | Model kapsamındaki örnek | İki ayrı model sonucu | K2 |
| T08 / 03 | Bir model hata verir | Diğer sonuç korunur | K2 |
| T09 / 04 | Etiketli ve etiketsiz fixture | Doğru alan veya bulunamadı | K1 |
| T10 / 05 | 0, 1 ve 3 kişili örnekler | Kontrollü örneklerde doğru sayım | K3 |
| T11 / 06 | İki görünür yetişkin yüzü | Kişiyle eşleşen iki tahmin | K3 |
| T12 / 06 | Yüzü görünmeyen kişi | Kişi sayılır; yaş null | K3 |


STD kayıt alanları: Test ID, ilgili US, ön koşul, test adımı/girdi, beklenen sonuç, gerçekleşen sonuç, durum (Pass/Fail/Blocked), kanıt bağlantısı. Testler tamamlandığında fixture adı, sürüm ve tarih eklenir.

## 9. Otomatik testler ve kalite

White-box için pytest ile iç kod dalları ve bağımlılıkların mock edilmesi önerilir. Selenium bir arayüz/black-box testidir; ek olarak kullanılır, üç white-box testinin yerine sayılmaz. pytest kabulü öğretim elemanıyla faz 0’da teyit edilmelidir.


| Sahip | Önerilen white-box testleri |
| --- | --- |
| K1 | Dosya gerçek format kontrolü; boyut sınırının altı/üstü; metadata yok/var/okunamıyor dalları. |
| K2 | Yetersiz özellikte eşleştirme atlama; geometrik eşleşme filtresi; AI model hatasında ikinci modelin devam etmesi. |
| K3 | Kişi kutularının filtrelenmesi; yüz-kişi eşleşmesi; yüz yoksa yaş tahmini çağrısının atlanması. |


## Model değerlendirme

Klasik sahtecilik: bilinen kopyalama örnekleri ve temiz kontrol örnekleri. AI: bağımsız etiketli test seti, precision, recall, F1 ve confusion matrix; iki model ayrı raporlanır. Kişi: sayım mutlak hatası ve kontrollü örneklerde tam eşleşme. Yaş: gerçek yaşı bilinen izinli yetişkin örneklerinde MAE veya yaş aralığı doğruluğu. Eğitim ve test verileri ayrılır; eşik test setinde ayarlanmaz. Başarı eşikleri pilot sonuçlarıyla ekipçe belirlenir, ölçülmemiş doğruluk iddia edilmez.

## SonarQube ve teslim kanıtları

Kod analizi için Python kaynakları taranır, model ağırlıkları ve üçüncü taraf dosyaları hariç tutulur. Bugs, vulnerabilities, code smells, duplication ve coverage incelenir; pytest coverage raporu içe aktarılır. İlk ve son analiz ekranı saklanır; çözülemeyen bulgular açıklanır. Hedef: yeni kritik bulgu yok, otomatik testler geçiyor; kapsam hedefi pilot sonrası kararlaştırılır.

## Teslim kontrolü

README/kurulum; bağımlılık ve model lisans listesi; şartname ve ekleri; GitHub TaskBoard ekranı; wireframe ve uygulama görüntüleri; 6 US demo kanıtı; STD ve gerçek test sonuçları; white-box kodları ve çıktı; SonarQube ekranı; model değerlendirme raporu; sunum. Açık riskler: model lisansı/erişimi, donanım, GIF kapsamı ve test aracı kabulü. Faz 0’da çözülür veya hocaya danışılır.
