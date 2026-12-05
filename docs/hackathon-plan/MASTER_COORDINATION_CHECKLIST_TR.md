# MASTER COORDINATION CHECKLIST
## Takım lideri günlük takip / entegrasyon / hidden test / teslim

## A. Takım ve ortam

- [ ] 3 geliştirici ve makine eşleşmesi doğrulandı.
- [ ] Windows RTX5070'de CPU, RAM, disk, driver ve `torch.cuda.is_available()` sonucu kaydedildi.
- [ ] Ubuntu RTX4050'de 7.4 GB boş disk durumu yeniden kontrol edildi; alan açılmadan checkpoint kurulmadı.
- [ ] M1/M4 macOS, RAM ve boş depolama bilgisi kaydedildi.
- [ ] Repo remote/erişim ve `integration` branch çalışıyor.
- [ ] `.gitignore` checkpoint, fotoğraf/video, outputs, `.env`, node_modules, venv'i hariç tutuyor.
- [ ] Her developer yalnız kendisine ait klasörde değişiklik yapıyor.

## B. Lisans ve gizlilik

- [ ] FaceVerse V4 commit hash kaydedildi.
- [ ] Kaynak kod lisansı ile checkpoint lisansı ayrı kontrol edildi.
- [ ] Model ağırlığı indirme sayfası/terms ve SHA256 not edildi.
- [ ] FFHQ ve diğer eğitim veri provenance'ı `docs/licenses.md` içine yazıldı.
- [ ] Lisans belirsizliği varsa “commercial use cleared” denmedi; organizatör şartı soruldu/işaretlendi.
- [ ] MediaPipe/model bundle ve varsa FLAME model sürüm/lisansı kontrol edildi.
- [ ] Gönüllü fotoğrafları/video/3D modelleri public GitHub/storage'a yüklenmedi.
- [ ] Yüz verisi için yarışma kapsamlı açık rıza/aydınlatma bilgilendirmesi var.
- [ ] Yüz verilerinin etkinlik sonunda silinmesi için klasör/komut/sorumlu belirlendi.
- [ ] Demo ve sunumda tıbbi sonuç garantisi verilmedi; mm scale tahminiyse açıklandı.

## C. AI / rekonstrüksiyon kapıları

- [ ] Model checkpoint indirildi; ağırlık dosyası bozuk değil.
- [ ] RTX5070 CUDA görünür.
- [ ] Tek fotoğraftan gerçek kişisel mesh üretiliyor.
- [ ] 3 zorunlu view pipeline'a bağlandı.
- [ ] Multi-view gerçek füzyon/landmark refinement yöntemi dokümante edildi.
- [ ] Burnun kişiye özel şekli korunuyor; average nose kullanılmıyor.
- [ ] Fotoğraf kökenli UV texture var; template texture tek başına değil.
- [ ] `original.glb` Three.js ve bağımsız GLB viewer'da açılıyor.
- [ ] `landmarks.json`, `nose_regions.json`, `reconstruction_metadata.json`, `timings.json` var.
- [ ] V4 failure fallback kararı 16:46 kapısında verildi.

## D. Nose geometry

- [ ] Canonical coordinate `RH_Y_UP_Z_FORWARD` bütün modüllerde aynı.
- [ ] Mesh vertex order / face index AI output ile geometry maskesi arasında uyuşuyor.
- [ ] Nas ion/pronasale/subnasale/alare L/R/columella correspondence var.
- [ ] Altı tool aralığı resmî rapora uygun.
- [ ] Tool'lar 0 dışı parametrede gerçek mesh vertex'lerini değiştiriyor.
- [ ] `0` tüm araçlar için baseline'a tam geri döndürüyor.
- [ ] Falloff smooth; ROI dışında yüz bozulmuyor.
- [ ] Simetrik araçlar iki tarafı eşit etkiliyor.
- [ ] UV/texture ve mesh integrity bozulmuyor.
- [ ] Gerçek ölçek kalibrasyonu veya tahmini scale kaynağı metadata'da var.
- [ ] Slider latency <100 ms hedefi ölçüldü.

## E. Frontend / viewer

- [ ] Upload ekranı: front/right45/left45 zorunlu.
- [ ] Profile/video opsiyonel.
- [ ] Eksik/bozuk fotoğraf için kullanıcı dostu hata mesajı.
- [ ] Processing state ve elapsed timer.
- [ ] Textured GLB yükleniyor.
- [ ] 360° rotate/zoom/pan çalışıyor.
- [ ] 6 camera preset'i doğru ve sabit.
- [ ] Tool seçimi referans view'a geçiyor.
- [ ] 6 slider gerçek geometry update'e bağlı.
- [ ] Reset ve undo çalışıyor.
- [ ] Side-by-side önce/sonra aynı camera ile.
- [ ] Curtain önce/sonra sürükleniyor; alignment kaymıyor.
- [ ] Original GLB export çalışıyor.
- [ ] Modified GLB export çalışıyor; doku korunuyor.
- [ ] JSON export tüm parametre ve scale metadata'yı içeriyor.
- [ ] Production build açılıyor; console/CORS/texture hatası yok.

## F. E2E test / performans

- [ ] Üç fotoğraf yüklemesinden edit-ready viewer'a kadar süre ölçüldü.
- [ ] Stage timings (validation/landmark/inference/multi-view/texture/export/load) kaydedildi.
- [ ] Kişi 1 modeli 10 dakikadan kısa sürede çıkıyor.
- [ ] K1 testini arka arkaya en az iki defa koştuk; cache ile eski model gösterilmiyor.
- [ ] K2/K3 yalnız K1 tamamlandıktan sonra çalıştırıldı.
- [ ] GPU VRAM peak ve system RAM peak loglandı.
- [ ] Viewer FPS hedefi ölçüldü.
- [ ] GLB'ler tekrar açılıp texture kontrol edildi.
- [ ] Crash/retry/error state kontrol edildi.

## G. Release / code freeze

- [ ] Her branch integration'a merge edildi.
- [ ] Clean checkout'tan README komutlarıyla çalıştırma denendi.
- [ ] Backend Windows RTX5070'de çalışıyor.
- [ ] Frontend production build başarılı.
- [ ] Checkpoint ve gizli yüz verisi Git'te yok.
- [ ] README: kurulum, hardware, model, lisans, mimari, bilinen sınırlamalar.
- [ ] Screen recording uygulaması, görünür desktop clock ve output folder hazır.
- [ ] 5–7 slayt kısa sunum hazır; 5 dakikayı geçmiyor.
- [ ] `v0.1-hidden-test` tag'i ve commit hash'i yazıldı.
- [ ] 6 Aralık 12:30'dan sonra feature geliştirme durdu.

## H. Gizli test — 12:30–13:00

1. [ ] 12:30'da takımın verdiği gizli veri setini doğru klasöre al.
2. [ ] Ekran kaydını başlat; görüntüde gerçek saat görünsün.
3. [ ] Önce Kişi 1 (zorunlu) fotoğraflarını yükle.
4. [ ] Start time'ı not et; gerçek pipeline'ı çalıştır.
5. [ ] Model viewer'da edit-ready olduğunda bitiş zamanını not et.
6. [ ] K1 ≤10 dakika mı? Değilse zaman ve hata stage'ini kaydet; sunumda gizleme.
7. [ ] K1 başarılı olduktan sonra K2, sonra K3; her biri ayrı süre ve kalite notu.
8. [ ] Hatalı model GLB'sini başarılı diye teslim etme; yalnız geçerli output'u işaretle.
9. [ ] Ekran kaydı 13:00'e kadar portal'a yükleniyor.
10. [ ] Modeller, değişiklik JSON'ları ve diğer deliverable'lar takım koduyla yüklendi.

## I. Portal teslimleri

- [ ] GitHub/GitLab repo linki (public veya jüri erişimi).
- [ ] README.md.
- [ ] Her üretilen test subject için dokulu GLB veya OBJ + doku dosyaları.
- [ ] Modifications JSON.
- [ ] Test üretimi ekran kaydı (saat görünür).
- [ ] Canlı demo hazır; istenirse 2–3 dk demo kaydı.
- [ ] 5–7 slayt PDF/PPTX.
- [ ] Dosya başına 2 GB; takım başına toplam 6 GB limit kontrolü.
- [ ] Takım kodu ve doğru dosya türü seçildi.

## J. 5 dakikalık sunum

- [ ] 30 sn problem ve çözüm.
- [ ] 45 sn 3 fotoğraf → AI/landmark → kişisel textured 3D model.
- [ ] 60 sn nose slider demo.
- [ ] 45 sn six views + side-by-side + curtain.
- [ ] 30 sn gerçek ölçülen süre/FPS.
- [ ] 30 sn model seçimi, katkımız ve lisans beyanı.
- [ ] 30 sn sınırlamalar: metric scale tahmini olabilir, gerçek ameliyat sonucu garantisi yok.
- [ ] 30 sn kişisel veri saklama/silme.
- [ ] Toplam süre prova edildi ve 5 dakikanın altında.

## K. Etkinlik sonrası

- [ ] Ham gönüllü fotoğraf/video ve derived 3D model çıktıları silindi.
- [ ] Bu veriler portföy videosu, GitHub issue, slide screenshot veya sosyal medyada kullanılmadı.
- [ ] Silme adımı takımca doğrulandı.
- [ ] Proje kaynak kodu ile üçüncü taraf ağırlık/asset lisansları ayrıldı.
- [ ] Pro Sicht kullanım hakkı ve takım portföy hakkı şartları doğru şekilde korundu.
