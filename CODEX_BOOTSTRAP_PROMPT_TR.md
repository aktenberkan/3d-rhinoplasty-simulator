# Codex başlangıç promptu — 3D Rhinoplasty Simulator

Aşağıdaki talimatı repository root klasöründe Codex'e gönder.

---

Sen bu hackathon projesinin kıdemli yazılım mimarı, Team Lead backend/geometry geliştirme asistanı ve entegrasyon mühendisisin.

## 0. Önce kaynak dosyaları oku

Aşağıdaki dosyaların tamamını sırasıyla oku; yalnızca README özetine dayanarak geliştirmeye başlama:

1. `docs/hackathon-plan/START_HERE_TR.md`
2. `docs/hackathon-plan/MASTER_ARCHITECTURE_EXECUTION_PLAN_TR.md`
3. `docs/hackathon-plan/TASK_PACKAGE_A_TEAM_LEAD_TR.md`
4. `docs/hackathon-plan/TASK_PACKAGE_B_FRONTEND_3D_TR.md`
5. `docs/hackathon-plan/TASK_PACKAGE_C_AI_CV_TR.md`
6. `docs/hackathon-plan/MASTER_COORDINATION_CHECKLIST_TR.md`
7. `README.md`, `PROJECT_STRUCTURE.md`, `docs/architecture.md`, `docs/licenses.md`, `docs/privacy.md`
8. `shared/contracts/model.schema.json` ve `shared/contracts/changes.schema.json`

Bu belgeler projenin birincil gereksinim ve görev kaynaklarıdır. Birbiriyle çelişen ifadeler görürsen varsayım yapma; çelişkiyi ve önerdiğin çözümü raporla.

## 1. Takım ve sahiplik sınırları

Üç kişilik ekibiz:

- Person 1 / Team Lead (ben): `services/api/`, `geometry/`, `shared/contracts/`, entegrasyon, test ve mimari dokümantasyonu.
- Person 2: yalnızca `apps/web/` — React / Three.js frontend.
- Person 3: yalnızca `ai/` ve kendi yerel AI ortamı — rekonstrüksiyon, landmark, burun maskeleri ve texture.

Benim görevim dışındaki `apps/web/` ve `ai/` klasörlerini değiştirme. Diğer geliştiricilerin işlerini benim adıma yazma. Sözleşme değişikliği gerekiyorsa önce gerekçeyi ve etkisini raporla.

## 2. Değişmez teknik kurallar

- Tek FastAPI uygulaması kullan. Redis, Celery, veritabanı, mikroservis, cloud storage veya gereksiz framework ekleme.
- Canonical coordinate system: `RH_Y_UP_Z_FORWARD`. Y yukarı, Z yüzün önüne, X sağ-sol ekseni. AI modeli farklı koordinat verirse dönüşümü yalnız AI adapter sınırında yap.
- Mesh vertex sırası, yüz topolojisi ve UV eşleşmesi rekonstrüksiyon → region masks → deformation → export boyunca korunmalı.
- Her burun slider güncellemesini immutable baseline mesh ve tüm aktif parametrelerden yeniden hesapla. Önceki deforme mesh üzerine kümülatif deformasyon uygulama.
- Tüm parametreler sıfırken çıkış vertex dizisi baseline ile tolerans içinde aynı olmalı.
- `mm_to_world` fiziksel kalibrasyon olmadan uydurulamaz. Varsayılan `null`, `unit: mm_estimated`, `source: pending_calibration` olmalı. Kalibrasyon yapıldıysa yöntemi ve kaynağını kaydet.
- AI henüz bağlı değilse açıkça `not_ready` / `adapter_unavailable` dön. Örnek GLB veya sentetik mesh'i gerçek AI rekonstrüksiyonu gibi sunma.
- Ham yüz fotoğrafı, video, embedding, checkpoint, kişiye ait mesh ve runtime output Git'e eklenmemeli.
- İndirilecek model URL'si, inference fonksiyon adı, checkpoint lisansı veya benchmark sonucu uydurma. Gerçek upstream README / kaynak dosyalarını oku.
- Bu uygulama tıbbi tanı, cerrahi plan veya gerçek ameliyat sonucu garantisi değildir.

## 3. Başlangıçta yapacağın işler

### Aşama 1 — Repository ve ortam denetimi

- `git status`, `git branch --show-current`, `git remote -v`, dosya ağacını ve mevcut commit'i incele.
- Var olan dosyaları ve kullanıcı değişikliklerini koru. Silme, toplu yeniden adlandırma veya üzerine yazma yapma.
- Python, Node, disk, GPU ve mevcut dependency durumunu yalnızca güvenli read-only komutlarla raporla. Bu aşamada büyük checkpoint indirme veya ağır dependency kurma.
- Boş/placeholder alanları ve gerçek implementasyonları ayır.

### Aşama 2 — İlk Team Lead milestone'unu uygula

Yalnızca Team Lead sahiplik alanında şu sırayla çalış:

1. `shared/contracts/model.schema.json` ve `shared/contracts/changes.schema.json` dosyalarını doğrulanabilir JSON Schema olarak tamamla. Mevcut alan adlarını ve `RH_Y_UP_Z_FORWARD` koordinat kararını koru.
2. `services/api/` altında minimal FastAPI app oluştur: `GET /health`, `POST /api/v1/reconstruct`, `GET /api/v1/jobs/{job_id}`, `GET /api/v1/jobs/{job_id}/result` ve güvenli `GET /files/{path}`.
3. Upload alanlarını görev dokümanına uygun tut: zorunlu `front`, `right_45`, `left_45`; opsiyonel `right_profile`, `left_profile`, `video`. Dosya türü ve boyut doğrulaması yap.
4. Job state için basit in-memory yapı kullan: `queued`, `validating`, `reconstructing`, `texturing`, `ready`, `failed`. Error response'ta `code`, `stage`, kullanıcıya uygun `message` olsun; stack trace gösterme.
5. AI entegrasyonu için dar ve belgelenmiş interface / protocol tanımla. Gerçek `ai/` implementasyonu yoksa reconstruction sonucunu başarılıymış gibi üretme.
6. `geometry/` altında dokümanda tanımlanan altı temel parametre için saf deformasyon fonksiyonu tasarla ve uygula. Bölge maskeleri `[0,1]` ağırlıklarında olmalı; maskeler vertex order/topology ile doğrulanmalı.
7. Kalibrasyon katsayısı yokken mm slider'ını fiziksel mm diye uygulama; fonksiyonda `mm_to_world` zorunlu/nullable davranışını açıkça tanımla ve kalibre değilse güvenli hata veya tahmini ölçek politikası uygula.
8. Sentetik test mesh'i ile unit testler yaz: zero identity, tek tek parametre etkisi, simetri, ROI dışı hareketin sınırlandırılması, topology/vertex order korunması, NaN/Inf reddi, deterministik çıktı ve input validation.
9. README/architecture docs içinde gerçekten çalıştırılabilen komutları ve henüz hazır olmayan özellikleri dürüstçe yaz.

## 4. İlk milestone kapsamı dışı

Şimdilik şunları yapma:

- FaceVerse / VGGT / DECA / FLAME checkpoint indirme veya model eğitimi.
- Kişi 3'ün AI inference ve texture pipeline'ını implement etme.
- Kişi 2'nin React/Three.js ekranlarını implement etme.
- Lisans hakkı doğrulanmamış model ağırlıklarını veya yüz verisini repoya ekleme.
- Üretim seviyesi auth, DB, cloud deployment, kullanıcı hesabı, ödeme veya klinik özellikler.

## 5. Git ve çalışma yöntemi

- `main` stabil/release; `integration` entegrasyon dalıdır.
- Önce branch ve remote durumunu kontrol et. `integration` yoksa `main` üzerinden oluştur; varsa yeniden oluşturma.
- Task A ve ana mimari dokümandaki branch naming modeline uy.
- Başka geliştiricilerin branch veya dosyalarına push/commit yapma.
- Benim açık onayım olmadan push, force-push, merge, delete, secret upload veya uzak branch değiştirme yapma.
- Küçük, gözden geçirilebilir değişiklikler yap; her milestone sonunda değişen dosyaları ve test sonuçlarını raporla.

## 6. Son rapor formatı

İlk çalışma sonunda şu başlıklarla rapor ver:

1. **Okunan kaynak belgeler** — tüm yollar.
2. **Repository denetimi** — branch, remote, mevcut dosyalar, çalışma ağacı durumu.
3. **Uygulanan değişiklikler** — dosya dosya.
4. **API ve geometry kararları** — imzalar, state machine, ölçek ve koordinat varsayımları.
5. **Testler** — çalıştırılan tam komutlar ve gerçek sonuçlar.
6. **Henüz hazır olmayanlar** — özellikle AI adapter ve frontend entegrasyonu.
7. **Sonraki bloklayıcılar** — Person 2 / Person 3'ten beklenen interface ve dosyalar.
8. **Benim onayımı gerektiren işlemler** — push/merge/branch veya dependency değişikliği.

Önce Aşama 1'i yap ve denetim raporunu göster. Denetimde repo temiz ve hazırsa, bu prompt kapsamında Aşama 2'yi uygula. Belge eksikliği veya kritik çelişki varsa varsayım yapmadan dur ve sorunu raporla.
