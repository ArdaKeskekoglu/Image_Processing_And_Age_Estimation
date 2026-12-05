# Ortak API sözleşmesi — v0 taslak
Faz 0 onayı gerektirir. K1 koordine eder; K2 ve K3 alanlarını doğrular. Üç modülün birbirinden bağımsız çalışmasını sağlar.

`POST /api/analyze`: multipart `file`. `GET /health`: servis durumu. 400 bozuk dosya, 413 limit, 415 desteklenmeyen format, 500 beklenmeyen hata. Modül hatası geçerli görüntüde diğer sonuçları gizlemez.

Örnek şekil (örnek değerler gerçek tahmin değildir):
```json
{"analysis_id":"demo","image_info":{"format":"JPEG","width":640,"height":480},"metadata":{"status":"ok","findings":[]},"classical":{"status":"uncertain","findings":[]},"ai_models":[{"name":"model_a","status":"unavailable","score":null,"label":null},{"name":"model_b","status":"unavailable","score":null,"label":null}],"persons":[],"person_count":null,"warnings":["Örnek şema; gerçek analiz değil"]}
```
Durumlar: ok, uncertain, unavailable, error. `persons` öğesi: `id` geçici sıra no, `bbox` [x1,y1,x2,y2] orijinal piksel uzayı, `detection_score`, `age_estimate` (null veya Faz 0'da kararlaştırılan biçim), `age_status`. Kişi analizi başarılıysa `person_count` kişi sayısı; başarısızsa null (sıfır anlamına gelmez). Metadata bulguları etiket alanı/değeri; bulunamadı ve okunamadı durumları ayrılmalı. Skor anlamı ve aralığı model bazında belgelenir. Faz 0'da Pydantic şemaları, örnek fixture ve kontrat testleri yazılır; ortak onaysız kırıcı değişiklik yapılmaz.
