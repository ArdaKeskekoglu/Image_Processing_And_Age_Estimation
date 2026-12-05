# Git ve GitHub iş akışı
K1 repo ve Projects panosunu kurar. Üç üye kendi hesaplarıyla çalışır; main doğrudan push yerine PR ile güncellenir. GitHub planı destekliyorsa branch protection ve en az bir inceleme şartı açılır; desteklemiyorsa ekip kuralı olarak uygulanır.

Her issue için güncel main'den kısa ömürlü branch açın: `feature/k1-us01-upload`, `feature/k2-us02-orb`, `feature/k3-us05-count`. Aynı anda ortak dosyalara dokunmayın. Örnek:
```bash
git switch main
git pull --ff-only
git switch -c feature/k1-us01-upload
```
Görev bitince `git status`, `git diff`, ilgili testler, sonra onayla `git add <ilgili-dosyalar>`, `git commit -m "feat(us-01): validate image uploads"`, `git push -u origin feature/k1-us01-upload`. GitHub üzerinden PR açın. İnceleme ve testlerden sonra merge; ardından yeni göreve güncel main'den başlayın. Çakışma halinde diğer üyenin değişikliğini silmeyin; birlikte çözün.

Pano: Backlog → Ready → In progress → Review → Test → Done. Her kartta faz, US, sahip, bağımlılık, kabul kriteri ve kanıt. Faz kapısı: üç PR/teslim incelendi, testler raporlandı, açık riskler kaydedildi. K1 koordinasyon sağlar; K3 test raporlarını toplar. Herkes kendi testini yazar.
