# BAŞLANGIÇ — 3 Geliştirici / 4 Bilgisayar Hackathon Planı

Bu klasör, Marmara Bölgesi Yapay Zekâ Hackathonu'ndaki Fotoğraftan 3D Burun Simülasyonu görevi için hazırlanmıştır. Her görev dosyası tek başına ilgili geliştiriciye gönderilebilir.

## Önce şu sırayla ilerleyin

1. **`MASTER_ARCHITECTURE_EXECUTION_PLAN_TR.md`** — teknik kararlar, ortak mimari, donanım yerleşimi, API ve 24 saatlik takvim.
2. **`TASK_PACKAGE_A_TEAM_LEAD_TR.md`** — Kişi 1: koordinasyon, backend, deformasyon ve entegrasyon.
3. **`TASK_PACKAGE_B_FRONTEND_3D_TR.md`** — Kişi 2: React, Three.js, viewer ve karşılaştırma.
4. **`TASK_PACKAGE_C_AI_CV_TR.md`** — Kişi 3: RTX 5070, AI, çoklu görünüm ve doku.
5. **`MASTER_COORDINATION_CHECKLIST_TR.md`** — entegrasyon kapıları, test, kod dondurma, gizli test ve teslim.

## Takım ve bilgisayar eşlemesi

| Sorumlu | Bilgisayar | Birincil iş |
|---|---|---|
| Kişi 1 — takım lideri | Ubuntu RTX 4050 + MacBook Air M4 | mimari, FastAPI kodu, burun geometrisi, entegrasyon, QA |
| Kişi 2 — frontend/3D | Mac M1 | React, Three.js / React Three Fiber, GLB viewer, kontroller |
| Kişi 3 — AI/CV | Windows RTX 5070 | FaceVerse V4 denemesi, MediaPipe, çoklu görünüm, kişisel doku |

**Kanonik çalışma hedefi:** tek Git deposu, tek FastAPI uygulaması, tek AI çıkarım makinesi (ilk tercih RTX 5070 Windows), tek GLB/JSON sözleşmesi. Makineler arası dağıtık GPU veya mikroservis mimarisi kurmayın.

## Yarışma için kritik gerçek

Resmî gereksinim, kişiye benzeyen ve kişinin fotoğraflarından doku alan düzenlenebilir 3D kafadır. Ortalama yüz, ortalama burun, yalnızca 2D rötuş veya dokusuz gri mesh çekirdek beklentiyi karşılamaz. Gizli testte Kişi 1 zorunludur; Kişi 1'in modeli çıkmazsa takım puan alamaz. Kod 6 Aralık 2026 12:30'da donar; gizli test 12:30–13:00, sunum 13:30'dan itibaren ve en fazla 5 dakikadır.

## Bu paketin sınırları

FaceVerse V4, **denenmesi gereken birincil adaydır; çalışacağı veya lisansının tüm amaçlar için temiz olduğu garanti edilmemektedir.** Kaynak kod lisansı ile checkpoint ve eğitim verisi hakları ayrıdır. Kişi 3 ilk 2 saatte gerçek inference ve checkpoint/lisans durumunu kanıtlamazsa bu modele sınırsız zaman harcamayın. Fallback, üç fotoğrafla daha basit ama hâlâ kişiye özgü ve dokulu mesh üretme yoludur; jenerik/önceden hazırlanmış yüz, başarılı gizli test çıktısı olarak sunulamaz.

Başlangıç zamanı bu plan hazırlanırken 5 Aralık 2026 14:46 (Europe/Istanbul) kabul edilmiştir. 6 Aralık 12:30 kod dondurmaya yaklaşık **21 saat 44 dakika** kalmıştır. Takımın gerçek başlangıç saati farklıysa takvimi aynı sırayı koruyarak kaydırın.
