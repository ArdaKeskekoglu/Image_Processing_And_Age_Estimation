# Ajan çalışma kuralları
## Başlangıç protokolü
- Her görevde önce bu dosyayı, README, ilgili gereksinim, faz, API sözleşmesi ve kendi ilerleme dosyanı oku.
- Kullanıcıdan ekip rolü (K1/K2/K3), faz ve issue ID belirtilmemişse bunları netleştir. Git branch ve mevcut değişiklikleri kontrol et.
- Önce kapsam, değişecek dosyalar, bağımlılıklar, testler ve kabul ölçütlerini içeren kısa plan sun. Kullanıcı onayı olmadan uygulama koduna geçme.
- Kullanıcı onaylamadan sonraki faza geçme. Bir görev tamamlandığında dur ve sonuçları raporla.
## Sorumluluk sınırları
K1: US-01/04, backend/app, frontend, ortak API ve entegrasyon. K2: US-02/03, backend/forgery. K3: US-05/06, backend/person_age. Her üye kendi testleri ve docs/progress/K*.md dosyasından sorumludur. Dizinler öneridir; Faz 0'da sabitlenir.
Ortak şema, bağımlılıklar, CI ve ortak belgeler ekip onayı ile değişir. Başka üyenin modülünü izinsiz değiştirme; ihtiyaç varsa issue açılmasını öner. Ortak interface üzerinden çalış; eksik modülleri mock ile sınayabilirsin fakat mock'u gerçek sonuç diye gösterme.
## Güvenli geliştirme
- Onaysız commit, push, merge, reset, force push, dosya silme, paket/model indirme veya geniş kapsamlı refactor yapma. Mevcut kullanıcı değişikliklerini koru.
- Dosya formatını içerikten doğrula, boyut sınırlarını uygula. Görüntüleri varsayılan olarak saklama veya dış hizmete gönderme. Yalnız izinli/lisanslı örnekler; kimlik tespiti yok. Yaş tahmini erişim veya hukuki karar için kullanılmaz.
- AI etiketi yokluğu gerçeklik kanıtı değildir. Modellerin belirsizliklerini ve hatalarını ayrı göster. Model kapsamı ve lisansı doğrulanmadan hazır kabul etme.
- Sır, kişisel fotoğraf, model ağırlıkları ve büyük veri setlerini repoya ekleme.
## Test ve bitirme
Her görev için ilgili birim testleri ve STD senaryolarını güncelle; çalıştırılan komut, gerçek çıktı, geçmeyen veya çalıştırılmayan testleri yaz. Başarı uydurma. Kabul kriteri sağlanmadan Done işaretleme. Kendi ilerleme dosyana issue, değişiklikler, test kanıtı, açık risk ve sonraki öneriyi ekle. PR açılması/merge için kullanıcı onayı iste. Faz kapanışı üç üyenin ortak onayıdır.
