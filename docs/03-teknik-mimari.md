# Teknik Mimari

## 4. Teknik tasarım

Öneri: Python + FastAPI, HTML/CSS/JavaScript ve Bootstrap, OpenCV, Pillow, PyTorch veya TensorFlow, pytest, GitHub Projects ve SonarQube. Sürümler faz 0’da sabitlenir. Ağır model eğitimi yerine lisansı ve veri kapsamı uygun önceden eğitilmiş modeller tercih edilir.

## Katmanlar ve akış

Tarayıcı → API / dosya doğrulama → AnalysisService (orkestrasyon) → MetadataService + ClassicalForgeryService + AIForgeryService + PersonAgeService → ortak sonuç nesnesi → sonuç ekranı. Modeller ayrı servislerdir; Strategy kalıbı ile alternatif modeller değiştirilebilir. Model yükleme tek merkezden yönetilir. İlk sürümde veritabanı gerekmiyor; geçmiş istenirse ayrıca tasarlanır. Bu nedenle veritabanı normalizasyonu şu an uygulanabilir değildir.


| Modül | Teknik yaklaşım |
| --- | --- |
| Dosya ve metadata | Pillow ile gerçek format kontrolü; EXIF/XMP/PNG metin alanları ve varsa provenance bilgileri. AI etiketi yoksa “etiket bulunamadı”, gerçek demek değildir. |
| Klasik sahtecilik | ORB veya SIFT ile aynı görüntüde kopyalanmış bölgelerin özellik eşleşmesi ve geometrik tutarlılık kontrolü; sadece uygun sahtecilik türleri için. |
| AI sahtecilik | İki ayrı model: ör. CNN tabanlı Xception ve bağımsız ViT tabanlı sınıflandırıcı. Model kapsamı ve veri seti belgelenir; skorlar ayrı sunulur. |
| Kişi ve yaş | YOLO kişi tespiti; ayrı yüz dedektörü ve yaş modeli. Yüzler kişi kutularıyla eşleştirilir; görünmeyen yüz için “tahmin yok”. |


## Sınırlar ve güvenlik

JPEG, PNG, GIF (ilk kare; arayüzde açıkça belirtilir) ve isteğe bağlı WEBP. Önerilen sınır 10 MB ve 20 megapiksel; bozuk veya uyumsuz dosyalar reddedilir. Görüntüler varsayılan olarak saklanmaz. İzinli/lisanslı örnekler kullanılır; model sonuçları belirsizlikle sunulur. Yaş, erişim kontrolü veya hukuki karar için kullanılmaz.
