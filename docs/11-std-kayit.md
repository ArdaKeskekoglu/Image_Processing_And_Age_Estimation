# STD uygulama kayıtları
Henüz çalıştırılmadı. Senaryo tanımları 05-test-ve-kalite.md içindedir. Her testin gerçek girdisi ve adımları yürütme sırasında ayrıntılandırılır.

| ID | Fixture / ön koşul | Adımlar | Beklenen | Gerçek | Durum | Kanıt / tarih / sürüm |
|---|---|---|---|---|---|---|
| T01 | — | — | 05-test-ve-kalite.md | — | Çalıştırılmadı | — |
| T02 | — | — | 05-test-ve-kalite.md | — | Çalıştırılmadı | — |
| T03 | — | — | 05-test-ve-kalite.md | — | Çalıştırılmadı | — |
| T04 | — | — | 05-test-ve-kalite.md | — | Çalıştırılmadı | — |
| T05 | Kontrollü sentetik copy-move PNG (`640x480`, deterministik yama) | `POST /api/analyze` (enjeksiyonlu K2 SIFT) | Algoritma adı (`SIFT`), eşleşme kanıtı ve orijinal piksel uzayında şüpheli bölge `bbox`'ları | `status=ok`, `algorithm=SIFT`, `match_count>=8`, `>=2` geçerli `bbox` üretildi | Geçti (K2 enjeksiyonlu) | `tests/api/test_k2_std_suite.py::test_std_t05_us02_copy_move_detected_with_algorithm_and_bboxes` / 2026-12-12 / `feature/forgery` |
| T06 | Düşük dokulu düz renkli PNG (`320x240`, tek renk) | `POST /api/analyze` (enjeksiyonlu K2 SIFT) | Yetersiz özellik nedeniyle `uncertain` durum ve boş bulgu listesi | `status=uncertain`, `findings=[]`, belirsizlik açıklaması döndü | Geçti (K2 enjeksiyonlu) | `tests/api/test_k2_std_suite.py::test_std_t06_us02_low_texture_returns_uncertain` / 2026-12-12 / `feature/forgery` |
| T07 | Geçerli PNG + çevrimdışı (`HF_HUB_OFFLINE=1`) ConvNeXT CNN + NYUAD ViT | `POST /api/analyze` (enjeksiyonlu 2 gerçek K2 AI modeli) | İki bağımsız model ayrı `name`, `score` (`0–1`), `label`, `score_meaning`, `threshold` üretir | `convnext_ai_detector` ve `vit_nyuad_ai_detector` ayrı geçerli skor ve etiket üretti | Geçti (K2 enjeksiyonlu) | `tests/api/test_k2_std_suite.py::test_std_t07_us03_two_independent_real_ai_models_return_separate_scores` / 2026-12-12 / `feature/forgery` |
| T08 | Model A hatalı/bozuk loader + Model B gerçek çevrimdışı ViT + SIFT + metadata | `POST /api/analyze` (kısmi AI hata izolasyonu) | Hatalı model `status=error`, `score=None`, `label=None`; 2. AI modeli, SIFT ve metadata korunur | `convnext_ai_detector=error (null)`, `vit_nyuad_ai_detector`, `classical` ve `metadata` korundu | Geçti (K2 enjeksiyonlu) | `tests/api/test_k2_std_suite.py::test_std_t08_us03_single_ai_model_failure_preserves_other_model_and_modules` / 2026-12-12 / `feature/forgery` |
| T09 | — | — | 05-test-ve-kalite.md | — | Çalıştırılmadı | — |
| T10 | — | — | 05-test-ve-kalite.md | — | Çalıştırılmadı | — |
| T11 | — | — | 05-test-ve-kalite.md | — | Çalıştırılmadı | — |
| T12 | — | — | 05-test-ve-kalite.md | — | Çalıştırılmadı | — |
