# Faz Plani

## 6. Faz planı • hazırlık ve prototip

Önerilen takvim: 4 hafta / 28 gün. Teslim tarihi bilinmediği için göreli günler kullanılmıştır. Her fazda üç kişi paralel çalışır; faz kapanışında ortak kontrol yapılır.

## Faz 0 | Gün 1–2 | Analiz ve hazırlık

K1: repo, board, şartname, API sözleşmesi, wireframe.

K2: sahtecilik türlerini ve iki model adayını seç; lisans/veri kontrolü.

K3: kişi/yüz/yaş modellerini seç; test veri seti ve ölçütleri belirle.

Çıkış: görev kartları, onaylı sözleşme, çalışabilir ortam ve ortak JSON şeması.

## Faz 1 | Gün 3–5 | Teknik iskelet

K1: FastAPI, yükleme arayüzü, format doğrulama, mock sonuçlar.

K2: ORB/SIFT prototipi ve kontrollü kopyalama örnekleri.

K3: kişi dedektörü prototipi ve sayım testi.

Çıkış: geçerli dosya yüklenir, her prototip bağımsız çalışır.

## Faz 2 | Gün 6–9 | İlk işlevsel modüller

K1: metadata ayrıştırma, AI tag durumları ve hata yönetimi.

K2: klasik sahtecilik servisinin tamamlanması, birim testleri.

K3: yüz ve yaş modeli prototipi, eşleştirme denemeleri.

Çıkış: US-01/02/04 ve temel US-05 demo; US-06 prototip.

## Faz 3 | Gün 10–14 | Yapay zekâ modülleri

K1: API entegrasyonu, modül durumları, sonuç arayüzü.

K2: iki AI modelini bağla, eşik/etiket sözleşmesini ve model testlerini hazırla.

K3: çok kişili yaş tahmini, yüz bulunamaması ve kutu dönüşümleri.

Çıkış: altı US için ilk uçtan uca çalışan sürüm.

## 7. Faz planı • entegrasyon ve teslim

## Faz 4 | Gün 15–18 | Entegrasyon

K1: hata ve yükleme durumları, duyarlı UI, servis entegrasyonu.

K2: iki AI modelini aynı örneklerde değerlendir; yanlış pozitifleri kaydet.

K3: kişi/yaş ölçümleri, kalabalık ve yüzsüz senaryolar.

Çıkış: ortak şemaya uyum, tüm modüllerin hata izolasyonu ve demo.

## Faz 5 | Gün 19–22 | Yazılım sınama

K1: yükleme, metadata ve API testleri; Selenium uçtan uca test.

K2: algoritma dalları, model hatası ve eşik sınırı testleri.

K3: eşleştirme, sayım, yaş yok durumları; STD ve test sonuçlarını birleştir.

Çıkış: en az 5 STD ve 3 white-box testi; önerilen 12 STD ve 9 birim testi.

## Faz 6 | Gün 23–25 | Kalite ve iyileştirme

K1: tekrarlanan kod ve API hatalarını düzelt; kurulum dokümanı.

K2: sahtecilik kodu kalite bulgularını gider; model raporunu tamamla.

K3: SonarQube analizi, kalite ekran çıktısı, yaş/kişi modülü düzeltmeleri.

Çıkış: kalite raporu, regresyon testi, açık sorunların listesi.

## Faz 7 | Gün 26–28 | Teslim ve sunum

K1: şartname, mimari, TaskBoard, README ve paketleme.

K2: sahtecilik demo örnekleri ve algoritma karşılaştırma sunumu.

K3: STD, otomatik test raporu, kalite kanıtı ve kişi/yaş demosu.

Çıkış: temiz ortamda kurulum, ortak prova, sürüm etiketi ve teslim paketi.
