# MASTER ARCHITECTURE & EXECUTION PLAN
## Fotoğraftan Kişiye Özel 3D Burun Simülasyonu — 24 saat / 3 geliştirici / 4 bilgisayar

**Planlama referans zamanı:** 5 Aralık 2026, 14:46 (Europe/Istanbul)  
**Kod dondurma:** 6 Aralık 2026, 12:30  
**Gizli test:** 6 Aralık 2026, 12:30–13:00  
**Sunum:** 6 Aralık 2026, 13:30'dan itibaren; takım başına en fazla 5 dakika.

---

## 1. Yönetici kararı

Bu sprintte sıfırdan büyük bir ağ eğitilmeyecek. Yarışmanın çekirdek gereksinimlerini karşılamak için tek bir düzenlenebilir mesh hattı kurulacak:

**3 fotoğraf → kalite/poz kontrolü → landmark → AI tabanlı başlangıç yüz/head mesh'i → çoklu görünümle kişiselleştirme → fotoğraflardan UV doku → burun ROI/maskeleri → 6 deterministik deformasyon → GLB → React/Three.js viewer → karşılaştırma ve JSON.**

### Seçilen teknoloji yönü

| Katman | İlk tercih | Kim / makine | Not |
|---|---|---|---|
| Yüz/poz landmark | MediaPipe Face Landmarker + OpenCV | Kişi 3 / RTX 5070 Windows | 478 landmark, görüntü/video; yüz kalitesi ve hizalama |
| Baş rekonstrüksiyon adayı | FaceVerse V4 | Kişi 3 / RTX 5070 Windows | ResNet50, yüz/head parametreleri; önce gerçek inference ile doğrula |
| Multi-view füzyon | FaceVerse parametre/mesh çıktısı + landmark reprojection kontrolü | Kişi 3 | Modelin gerçek API'si incelendikten sonra en küçük güvenilir füzyon |
| Kişisel doku | Girdi fotoğraflarından görünürlük/açı ağırlıklı UV projeksiyon ve harmanlama | Kişi 3 | Sadece modelin sentetik texture çıktısına güvenme |
| Mesh/deformasyon | Sabit topoloji + önceden hesaplı vertex maskeleri + yumuşak ağırlıklı displacement | Kişi 1 | Slider anında; her seferinde AI çağrısı yok |
| Backend | Python 3.9 + FastAPI, tek uygulama | Kişi 1 kodlar; Kişi 3'ün Windows makinesinde çalıştırılır | Tek GPU'ya yakın tek servis; bellek içi job durumu |
| Frontend | React + TypeScript + Vite + Three.js/R3F | Kişi 2 / Mac M1 | GLB örneğiyle hemen başlar |
| Dışa aktarma | Three.js GLTFExporter (binary GLB) + JSON | Kişi 2 | Geometry/material/texture korunumu test edilecek |

**Kanonik AI + API host:** ilk tercih Windows RTX 5070 (8 GB VRAM).  
**İkincil hesaplama:** Ubuntu RTX 4050 (6 GB VRAM), ancak disk ve RAM belirsizlikleri giderilmeden model checkpoint'i kurmayın.  
**Frontend:** M1 Mac.  
**Koordinasyon/demo:** M4 Air.

Bu, önerilen başlangıç kararıdır; RTX 5070 üzerinde modelin ilk inference'ı ve VRAM tüketimi kanıtlanmadan “çalışıyor” kabul edilmez.

## 2. Resmî kuralların teknik önceliğe çevrilmesi

### Mutlaka çalışması gerekenler (P0)

1. Ön, sağ 45° ve sol 45° fotoğraf kabulü; yanlış/eksik girdide anlaşılır uyarı.
2. Kişiye özgü, döndürülebilir 3D kafa; özellikle burnun kişiye ait geometrisi.
3. Kişinin fotoğraflarından türetilmiş yüz dokusu; göz, kaş, dudak ve cilt mümkün olduğunca tanınabilir.
4. Altı temel nose slider ve resmi aralık/birimleri.
5. Altı sabit kamera: ön 0°, sağ +45°, sağ profil +90°, sol −45°, sol profil −90°, alttan.
6. Araç seçildiğinde ilgili referans kameraya geçiş.
7. Aynı kamera ile önce/sonra yan yana; sürüklenebilir curtain.
8. Reset ve en az bir seviyeli undo.
9. Orijinal dokulu GLB ve değişiklik JSON'u dışa aktarımı.
10. Gizli testte Kişi 1 modelinin 10 dakika içinde üretimi.

### İsteğe bağlı (P1, P2)

- Beş dakikanın altı işlem süresi bonus hedefi; üç dakikanın altı ikinci hedef; bir dakikanın altı yalnızca ölçülürse beyan edilecek.
- Kısa video (+5) — fotoğraf hattı sabitlenmeden uygulanmayacak.
- Kişi 2 ve 3 için ayrı model (+5'er) — Kişi 1 başarılı olduktan sonra.
- Altı ek araç, ölçüm çizgileri, renkli fark haritası, 6 açılı pafta.
- Responsive arayüz.

**Önemli çelişki:** Derin araştırma raporunun MVP önerisi “ortalama kafa + 2–3 slider ve doku olmadan prototip” seçeneğini de anıyor. Bu, teknik fizibilite demosu olabilir ama resmî yarışma kriterini karşılamaz. Resmî rapor önceliklidir; bunu ana çözüm veya gizli test teslimi olarak seçmeyin.

## 3. Puan stratejisi

| Kriter | Puan | Uygulama önceliği |
|---|---:|---|
| Benzerlik ve gerçekçilik | 40 | En yüksek: kişiye ait nose, doku, yüz bütünlüğü |
| Burun düzenleme araçları | 30 | 6 temel aracı gerçek geometriye bağla; 24 puanlık temel kısmı bitir |
| Önce/sonra | 20 | 6 görünüm, yan yana, curtain ve otomatik kamera |
| Sunum/teknik derinlik | 10 | Mimari, lisans, kısıtlar, demo ve süreyi dürüst anlat |
| Hız bonusu | +5 / +10 / +20 | Resmî eşikler: <5 dk, <3 dk, <1 dk; birikimli saymayın, teyit edilmedikçe en yüksek uygun seviye |
| Video | +5 | Yalnız fotoğraf pipeline'ı güvenilir olduktan sonra |
| Ek Kişi 2/3 | +5 / kişi | Her biri 10 dk içinde ve en az “kabul edilebilir” benzerlikteyse |

Kişi 1'in modeli 10 dakika içinde oluşmazsa yarışma raporuna göre takım puan alamaz. Dolayısıyla Kişi 1'de başarı; Kişi 2/3, video ve bonuslardan önce gelir.

## 4. Gerçek donanım yerleşimi

### Makine tablosu

| Makine | Bilinen durum | Kullanım kararı | Kısıt / kontrol |
|---|---|---|---|
| Ubuntu laptop | Ryzen 7 7735HS, RTX 4050 Laptop 6 GB, Ubuntu 26.04.1, driver 595.99.02, root 98 GB; yalnız 7.4 GB boş | Kişi 1: backend/geometry geliştirme, CPU test, ikincil GPU deneyi | Model kurmadan önce alan aç; 22 GiB görünen RAM ile 32 GB beyan farkını cgroup ile doğrula; `nvcc` gerekmedikçe kurma |
| M4 Air | Apple Silicon M4; RAM/disk/macOS bilinmiyor | Koordinasyon, repo, docs, browser QA, demo yedek | `system_profiler` ile kapasite/boş alanı kontrol et; AI GPU inference makinesi olarak planlama |
| M1 Mac | Apple Silicon M1; RAM/disk/macOS bilinmiyor | Kişi 2 React/R3F geliştirme | CUDA kurma; Node sürümünü sabitle; GLB boyutunu optimize et |
| Windows laptop | RTX 5070 Laptop 8 GB, driver 621.47, RAM 32 GB olarak beyan edilmiş; CPU/disk/Windows bilinmiyor | Kişi 3 AI/CV ve kanonik FastAPI host | Native Windows ilk tercih; PyTorch wheel CUDA runtime kullanır; model inference VRAM'i ölç |

### İlk 10 dakikada donanım kontrolü

**Ubuntu RTX 4050 (Kişi 1):**

```bash
nvidia-smi
free -h
cat /sys/fs/cgroup/memory.max 2>/dev/null || true
cat /proc/meminfo | head
 df -h /
df -i /
python3 --version
nvcc --version 2>/dev/null || echo "nvcc yok; şimdilik sorun değil"
du -xhd1 ~ 2>/dev/null | sort -h | tail -20
```

Alan açma önerisi (önce neyin silineceğine bakın; körlemesine silmeyin):

```bash
pip cache info
pip cache purge
sudo apt clean
# Conda kullanılıyorsa ve eski paketlere ihtiyaç yoksa:
conda clean -a
```

Root'ta en az 15–20 GB boş yer sağlanamıyorsa checkpoint'i bu makineye taşımayın. RAM farkı container/cgroup kısıtından kaynaklanabilir; host RAM'i doğrulanmadan 32 GB kullanılabilir varsaymayın.

**Windows RTX 5070 (Kişi 3, PowerShell):**

```powershell
nvidia-smi
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
Get-CimInstance Win32_ComputerSystem | Select-Object @{N='RAM_GB';E={[math]::Round($_.TotalPhysicalMemory/1GB,1)}}
Get-Volume | Select-Object DriveLetter,FileSystemLabel,@{N='FreeGB';E={[math]::Round($_.SizeRemaining/1GB,1)}},@{N='TotalGB';E={[math]::Round($_.Size/1GB,1)}}
Get-ComputerInfo | Select-Object WindowsProductName,WindowsVersion,OsBuildNumber
py -0p
```

**M1/M4 Mac (ikisi için de):**

```bash
system_profiler SPHardwareDataType SPStorageDataType
sysctl -n hw.memsize
sw_vers
df -h /
node --version
npm --version
```

### Windows mu WSL2 mi?

İlk tercih **native Windows**, çünkü FaceVerse V4 deposu Windows/Python 3.9 için önceden derlenmiş Sim3DR uzantısından söz ediyor. Native kurulum 30 dakikalık ilk kapıda çalışmazsa, önce hatanın CUDA mı, Python ABI mı, C++ extension mı olduğunu ayırın. Sadece model bağımlılıkları WSL2'yi destekliyorsa WSL2'ye geçin. WSL2'ye “belki daha kolaydır” diye otomatik geçmeyin. İkinci GPU olarak RTX 4050'ye geçiş de disk/bağımlılık doğrulamasından sonra.

`nvidia-smi` içinde görünen CUDA sürümü, CUDA Toolkit / `nvcc` kurulu olduğu anlamına gelmez. PyTorch'un CUDA'lı wheel'i gerekli runtime bileşenlerini beraberinde getirir; `nvcc` yalnız bir paket kaynak kod derlemesi gerçekten istiyorsa gereklidir.

## 5. AI model seçimi, lisans ve fallback

### Birincil aday: FaceVerse V4

Neden ilk aday?

- ResNet50 tabanlı bir encoder ve 621 boyutlu bir parametre vektörü rapor ediyor (shape, expression, texture, lighting, pose/translation ve gözlerle ilgili parametreler).
- Tek fotoğraf, klasör ve video girişine yönelik inference kodu sunuyor.
- Depo, RTX 3060 Laptop GPU'da 480p webcam akışında 25 FPS üzeri sonuç bildirmiş. Bu, RTX 5070'de kesin süre/FPS garantisi değildir; yalnızca makul bir ilk deneme gerekçesidir.
- Sabit topolojiye yakın bir yüz/head mesh ve parametreler vermesi, burun maskesi/vertex deformasyonu için genel NeRF/point-cloud yöntemlerinden daha uyumludur.

**İlk kapı:** Kişi 3 16:45'e kadar bir örnek fotoğraftan gerçek mesh çıkarıp GLB/OBJ/PLY benzeri somut çıktıyı ve inference süresini göstermelidir. Çıktı formatı ve kod API'si depodaki gerçek örnekten doğrulanacak; tahmin edilmeyecek.

### Lisans kapısı — kritik

Üç şeyi ayrı tutun:

1. **Kaynak kod lisansı:** FaceVerse V4 GitHub deposu MIT olarak işaretlenmiş.
2. **Model ağırlıkları/checkpoint:** Depodaki checkpoint dosyası için erişim ve lisansın kod lisansıyla aynı olduğu varsayılmayacak. Model dosyasının indirme sayfasındaki/README'deki koşulu ayrıca kaydedilecek.
3. **Eğitim verisi/provenance:** FaceVerse V4 deposu FFHQ gibi kaynaklarla ilişkili eğitim/ön eğitimden söz ediyor. NVIDIA FFHQ veri seti CC BY-NC-SA koşullarıyla dağıtılmıştır. Bu bilgi, checkpoint'in lisansını tek başına belirlemez; ancak model ağırlıklarının ve ticari ürün kullanımının lisans yönünden ayrıca incelenmesi gerektiğini gösterir.

Yarışma raporu, üçüncü taraf model/kütüphane lisanslarının geçerli olduğunu ve kullanılan modellerin lisansının README/sunumda açıklanmasını istiyor. Pro Sicht'in yarışma çıktıları için geniş kullanım hakkı olması, üçüncü taraf ağırlık lisanslarını ortadan kaldırmaz. Bu nedenle README'de **code: MIT / weights: ayrı koşul teyit edilmeli / training data: FFHQ dahil kaynaklar; NC-SA veri lisansı riski** şeklinde doğru ve ihtiyatlı beyan yapın. Organizasyonun bu model/weights kullanımına dair şartını yazılı olarak netleştirmeden, “ticari kullanım serbest” demeyin.

### Neden diğerlerini birincil yapmıyoruz?

| Aday | Karar | Gerekçe |
|---|---|---|
| FLAME 2023 Open | Şablon/alternatif | Sabit topoloji yararlı; ancak tek başına fotoğraftan kişisel mesh çıkaran inference pipeline değildir. FLAME 2023 Open için CC BY koşulu belirtilirken eski FLAME sürümleri akademik/non-commercial olabilir; model sürümünü karıştırmayın. |
| DECA / EMOCA | Ana hat değil | Yüz rekonstrüksiyonuna uygun; ancak DECA model/repo lisansı non-commercial research olarak belirtiliyor. Pro Sicht'in kullanım koşullarıyla ticari ürünleşme niyeti varsa haklar sorunlu olabilir. |
| MICA | Ana hat değil | FLAME2020 ve ayrı model dosyaları/bağımlılıkları gerekiyor; FLAME2023 Open ile doğrudan drop-in olduğu varsayılamaz. 24 saatlik kurulum/entegrasyon riski yüksek. |
| VGGT | Kullanma | Genel çoklu-görünüm sahne rekonstrüksiyonu; sabit topolojili, kolay düzenlenebilir burun mesh'i veren hazır rhinoplasty pipeline değil. Checkpoint erişim/lisans/VRAM ek risk. |
| NeRF / 3D Gaussian splatting | Kullanma | Fotogerçekçi görünüm sağlayabilir ama bu yarışmanın istediği düzenlenebilir mesh ve vertex bazlı burun slider'ına doğrudan uygun değil. |
| Sıfırdan eğitim | Yapma | Veri, süre ve donanım gerçekçi değil; resmi rapor da hazır açık modellerin kullanımına izin veriyor. |

### Fallback yaklaşımı

1. **FaceVerse V4 çalışır ama doku yetersizse:** mesh'i koru; gerçek fotoğraflardan UV projeksiyon/harmanlamayı ayrı geliştir.
2. **V4 mesh var ama çoklu görünüm füzyonu eksikse:** en iyi kalite/poz fotoğrafını başlangıç fit'i seç; diğer iki görüntüyü landmark reprojection / pose / nose residual düzeltmesi için kullan. Sadece bağımsız üç parametre vektörünü körlemesine ortalama yapma.
3. **V4 çalışmazsa:** aynı süre içinde kurulu ve izinli bir alternatif 3DMM/FaceVerse-family demo'su veya basit parametric fitting ile kişisel landmark uyumlu mesh üretimini değerlendir. Sadece önceden hazırlanmış generic GLB'yi “kişinin rekonstrüksiyonu” diye teslim etme. Fallback'ın scoring gap'ini takım bilsin.
4. **Hiçbir gerçek kişisel mesh üretimi yapılamıyorsa:** çalışan UI/slider demosu ayrı teknik prototip olarak saklanabilir ama A benzerlik kriterini karşılamadığını ve gizli test puan riski taşıdığını açıkça kabul edin. Bu sonuç başarılı hidden test olarak sunulamaz.

## 6. Görüntü işleme / kişiselleştirilmiş rekonstrüksiyon

### Girdiler

- Zorunlu: `front.jpg`, `right_45.jpg`, `left_45.jpg`.
- Opsiyonel: `right_profile.jpg`, `left_profile.jpg`, `rotation.mp4` (5–10 sn).
- Fotoğraf kalite kuralları: nötr ifade, alın açık, gözlüksüz, eşit iyi ışık, yüz kadrajda büyük, hareket bulanıklığı düşük.

### Pipeline

1. **Validation:** dosya açılabiliyor mu, çözünürlük yeterli mi, yüz sayısı bir mi, blur/brightness makul mü? Baş yönü beklenen yönde mi? Uygun değilse teknik olmayan hata mesajı üret.
2. **Face/landmark:** MediaPipe Face Landmarker veya V4'ün bağlı landmark sistemiyle 478 nokta + poz tespiti. Sağ/sol görünüm eşleşmelerinde yüz tarafını ve yaw işaretini doğrula.
3. **Normalize/crop:** göz, burun ve çene referansıyla ölçekle/hizala. Orijinal fotoğrafı `outputs/` dışında ya da Git'te tutma.
4. **Initial reconstruction:** FaceVerse V4 inference ile başlangıç mesh/parametre/doku üret. Tek tek inference sürelerini kaydet.
5. **Multi-view fitting:** mümkünse aynı shape/identity parametrelerini üç görünümün reprojection hatasını azaltacak şekilde ortaklaştır. V4'ün parametreleri ayrıştırılamıyorsa en iyi görüntüden fit et; diğerlerini landmark ve nose refinement için kullan. Camera pose/illumination/expression değerlerini kimlik parametresi gibi ortalama.
6. **Nose refinement:** burun landmark'larını mesh üstündeki karşılıklarla eşleştir: nasion, pronasale, subnasale, sağ/sol alare, columella. Ön + iki çapraz görüntüde burun izdüşüm hatası kontrol et. Profil opsiyonel girdiler değerli.
7. **Texture:** modelin template/generated texture'ını tek başına “kişinin fotoğraf dokusu” sayma. Girdi karelerini camera projection ile UV'ye aktar; görünürlük (z-buffer), görüş açısı, keskinlik ve renk tutarlılığına göre ağırlıklandır; dikiş geçişlerini yumuşat. Ön görünüm göz/kaş/dudak/ön yüz için; sağ-sol çapraz yanak ve burun yanları için; profil varsa lateral burun için kullan. Fotoğrafların görmediği ense/kulak/baş alanını model öncülüyle doldur ve bunu abartılı kalite iddiası yapma.
8. **Editable mesh:** yüzey topolojisini ve vertex index'lerini sabitle; yüz ve burun maskelerini bir kere çıkar.
9. **Export:** `baseline.glb` (mesh + UV + base color texture + material), `landmarks.json`, `reconstruction_metadata.json`.

### Çoklu görünüm füzyonu için karar ağacı

- V4 identity/shape parametrelerini her görüntü için veriyorsa: aynı kamera/ölçek normuna getir; her kareye confidence skoru ver; sadece kimlik/shape katsayılarını confidence-weighted optimize et. Expression, lighting, pose ve translation ayrı tutulmalı.
- Yalnız mesh veriyorsa: her mesh'i ortak canonical head frame'e getir; correspondence aynı topoloji ve vertex order ile sağlanmıyorsa vertex ortalaması yapma. Bunun yerine en iyi fit'i baz alıp diğer karelerden 2D landmark residual'iyle burun ROI'de kontrollü düzelt.
- İki durumda da üç fotoğrafı kullanmış olmak tek başına multi-view reconstruction kanıtı değildir. Kodda hangi aşamada ne kullanıldığı kayıt altına alınmalı.

### Ölçek ve “mm” doğruluğu

Üç telefon fotoğrafında bilinen fiziksel referans (cetvel/kart/kalibre kamera) yoksa mutlak milimetre ölçeği doğrudan gözlenemez. FaceVerse koordinatlarının mm cinsinden kalibre olduğu kanıtlanmadıkça slider değeri “klinik olarak ölçülmüş mm” değildir.

Uygulanacak politika:

- Önce modelin canonical scale/basis bilgisini kod ve dokümanda kontrol et.
- Güvenilir metric scale yoksa optional IPD (göz bebekleri arası değil, uygun anatomical interpupillary landmark ölçüsü) varsayımı/ölçek katsayısı kullan; varsayım adı ve katsayısı `reconstruction_metadata.json` içine yaz.
- UI/README'de **“mm (tahmini ölçek)”** veya “mm-equivalent” şeklinde açıkça belirt. Gerçek cerrahi/klinik ölçüm hassasiyeti iddia etme.
- Tüm mesh, kamera ve deformasyon hesapları aynı canonical unit sistemini kullanmalı.

## 7. 6 zorunlu burun aracı

Koordinat konvansiyonu: model canonical frame'de **Y yukarı, Z öne (yüze doğru), X sağ-sol**. X yönünün kişinin anatomik sağı/soluyla eşlemesi `coordinate_system.json` içinde bir kere sabitlenir. Her kamera bu frame'den üretilir.

Her slider için base mesh'e göre ofset uygulanır; mesh'i her slider değişiminde bir önceki deforme edilmiş halden tekrar deforme etmeyin. `basePositions` immutable saklanır. Toplam deformasyon, bütün aktif tool parametrelerinden baştan hesaplanır; böylece drift olmaz.

| Araç | Resmî aralık / referans | Etki | Yöntem |
|---|---|---|---|
| Dorsal hump / burun sırtı kemeri | −4…+2 mm; profil | Burun sırtı ridge/kemer verteksleri | Ridge vertex setinde ön-arka/normal displacement; dorsal ROI boyunca smoothstep/Gaussian falloff |
| Tip projection / burun ucu çıkıklığı | ±4 mm; profil + alt | Tip vertex seti | Pronasale çevresinde anterior Z displacement; subnasale/alar base çevresi ankraj |
| Tip rotation / burun ucu kalkıklığı | ±15°; profil | Tip ve supratip | Subnasale/alar base pivot çevresinde sagittal düzlemde rotation; çevre vertex'lerde yumuşak blend |
| Tip width / burun ucu genişliği | −3…+1 mm; ön + alt | Tip lobule | X ekseninde simetrik lateral/medial displacement; tip merkezinde en yüksek ağırlık |
| Alar base width / kanat tabanı genişliği | −4…+2 mm; ön + alt | Sağ/sol alare | İki alare bölgesini simetrik X yönünde hareket ettir; columella ve çevre yanak sabit/soft boundary |
| Dorsal width / burun sırtı genişliği | ±2 mm; ön | Dorsal bridge | Ridge iki yanındaki verteksleri simetrik X yönünde; medial çizgi ve uç bölgeleri kontrollü |

### Deformasyon fonksiyonu

Her araç için vertex `i` ve parametre `p` için:

```text
w_i = smoothstep(r_outer, r_inner, distance(vertex_i, roi_center_or_surface))
delta_i(p) = p * unit_direction_i * w_i
position_i = base_position_i + sum(delta_i(p_tool))
```

- `w_i` burun ROI merkezinde 1'e yakın, sınırda 0; yumuşak geçiş.
- Genişlik araçlarında sağ/sol maskeler aynı mutlak büyüklükte ters X yönünde hareket etmeli.
- Normalleri güncelle, UV/material/topoloji değiştirme.
- Slider 0 konumunda `basePositions` birebir geri gelir.
- Doku mesh üzerinde gerilse bile UV'yi yeniden hesaplama; dikiş/texture stretching kalite testinde gözle değerlendir.
- Mesh'te NaN/Inf, ters yüzey, delik, kopuk normal veya yüz dışı hareket saptanırsa export engellensin.

Gerçek mm-world conversion `mm_to_world` ile yapılır. Bu katsayı yalnız scale kalibrasyonundan sonra belirlenir; “yaklaşık IPD” varsayımı kullanıldıysa JSON'a yazılır ve kullanıcıya gizlenmez.

## 8. Frontend ve görüntüleme

Kişi 2'nin uygulaması modelin nereden geldiğini bilmek zorunda olmamalı; yalnızca sözleşmeye uygun GLB ve metadata beklemeli.

- R3F canvas ortada/ana alan; model en büyük görsel öğe.
- `OrbitControls`: sürükleme ile 360° döndürme, wheel/pinch zoom, pan.
- Six cameras: front, right45, right90, left45, left90, bottom.
- Slider seçimi -> ilgili camera preset.
- İki GLB/iki aynı geometry instance veya clone: before ve after; aynı projection, target, scale ve camera.
- Side-by-side: eşit boyutlu iki viewport; tek state'ten aynı kamerayı paylaş.
- Curtain: aynı viewport'ta iki render layer/clip; sürüklenen divider ile önce/sonra görünürlüğü.
- Reset: tüm tool değerlerini 0; Undo: parametre snapshot stack (en az son 20 eylem).
- Export original: inference'tan gelen baseline GLB; export modified: aktif deformasyonla GLB; export JSON: kullanılan tool parametreleri + scale + version + timestamp.
- Status: upload, validation, reconstruction, texture, ready; elapsed time ölç.

## 9. Backend ve veri sözleşmesi

Tek FastAPI process'i Windows RTX5070 üzerinde çalışır. Person 1 servis kodunu yazar, Person 3 AI adapter'ı bağlar ve inference GPU üzerinde aynı makinede koşar. Böylece GLB dosyası / büyük görüntüler diğer makineler arasında gereksiz taşınmaz. Frontend aynı LAN üzerinden HTTP ile çağırır.

### Önerilen endpoint'ler

| Method | Path | Amaç |
|---|---|---|
| GET | `/health` | service/model-ready bilgisi |
| POST | `/api/v1/reconstruct` | 3 zorunlu ve opsiyonel dosyaları alır, `job_id` döner |
| GET | `/api/v1/jobs/{job_id}` | queued/validating/reconstructing/texturing/ready/failed + elapsed |
| GET | `/api/v1/jobs/{job_id}/result` | baseline GLB ve metadata URL'leri |
| GET | `/files/{path}` | local static file delivery (sadece whitelist edilmiş çıktı dosyaları) |

### Multipart alanları

`front`, `right_45`, `left_45` zorunlu; `right_profile`, `left_profile`, `video` opsiyonel. `consent=true` alanı veya yerel yarışma veri kullanım onayı UI'dan alınır. Gizli test verisi için test organizasyonunun yönergesini takip edin.

### Başarılı cevap örneği

```json
{
  "job_id": "K1-20261206-001",
  "status": "ready",
  "elapsed_ms": 184200,
  "artifacts": {
    "baseline_glb": "/files/K1/original.glb",
    "landmarks": "/files/K1/landmarks.json",
    "metadata": "/files/K1/reconstruction_metadata.json"
  },
  "capabilities": {
    "editable_mesh": true,
    "photo_projected_texture": true,
    "nose_tools": ["dorsal_hump", "tip_projection", "tip_rotation", "tip_width", "alar_width", "bridge_width"]
  }
}
```

`elapsed_ms` yalnız upload başlangıcından viewer'da editable model hazır olana kadarki gerçek ölçüm olarak kabul edilmeli; AI worker start / file I/O / texture dahil dışarıda bırakılmamalı. UI'da görünen zaman aynı clock kaynağıyla ölçülür.

### `modifications.json` örneği

```json
{
  "schema_version": "1.0",
  "subject_id": "K1",
  "model_id": "K1-original-v1",
  "coordinate_system": "RH_Y_UP_Z_FORWARD",
  "scale": {"unit": "mm_estimated", "mm_to_world": 0.0123, "source": "estimated_ipd_assumption"},
  "modifications": {
    "dorsal_hump_mm": 0.0,
    "tip_projection_mm": 0.0,
    "tip_rotation_deg": 0.0,
    "tip_width_mm": 0.0,
    "alar_width_mm": 0.0,
    "bridge_width_mm": 0.0
  }
}
```

Yukarıdaki `mm_to_world` sayısı yalnız şema örneğidir; gerçek kullanımda ölçülmemiş sabit olarak kopyalanmamalı, pipeline'ın hesapladığı doğrulanmış katsayıyla değiştirilmeli.

### Job state

Bellek içi sözlük/queue yeterli. Redis, Celery, DB, authentication veya cloud storage eklemeyin. Tek kullanıcı/tek yarışma demo akışı hedefleniyor. Hatalarda `code`, `message`, `stage` döndürün; stack trace'i kullanıcıya göstermeyin.

## 10. Repo ve sahiplik

```text
nose-sim/
├── apps/
│   └── web/                         # Person 2
├── services/
│   └── api/                          # Person 1
│       ├── main.py
│       ├── routes.py
│       ├── schemas.py
│       └── storage.py
├── ai/                               # Person 3
│   ├── faceverse_adapter.py
│   ├── preprocess.py
│   ├── multiview.py
│   ├── texture_projection.py
│   └── quality.py
├── geometry/                         # Person 1
│   ├── landmarks.py
│   ├── nose_regions.py
│   ├── deform.py
│   └── calibration.py
├── shared/
│   └── contracts/
│       ├── model.schema.json
│       └── changes.schema.json
├── scripts/
│   ├── benchmark.py
│   ├── validate_mesh.py
│   └── run_hidden_test.ps1
├── docs/
│   ├── architecture.md
│   ├── licenses.md
│   └── privacy.md
├── models/                           # .gitignore; ayrı indirme
├── outputs/                          # .gitignore; test çıktıları
├── .gitignore
├── README.md
└── requirements-api.txt
```

### Branch modeli

- `main`: yalnız stabil/release.
- `integration`: Person 1 kontrolünde entegre edilen dal.
- Kişi 1: `feat/api-contract`, `feat/nose-deformation`.
- Kişi 2: `feat/web-viewer`, `feat/web-compare-export`.
- Kişi 3: `feat/ai-reconstruction`, `feat/texture-projection`.

Her 30–60 dakikada küçük commit/PR; bağımsız klasör sahipliği korunur. Checkpoint, ham fotoğraf, video, özel çıktı veya 100MB üstü model Git'e girmez. Code freeze anında `v0.1-hidden-test` tag'i basın ve commit hash'i not edin.

`.gitignore` minimum:

```gitignore
.venv/
venv/
node_modules/
.env
__pycache__/
*.pyc
models/**
outputs/**
*.pth
*.pt
*.ckpt
*.npy
*.mp4
*.mov
*.jpg
*.jpeg
*.png
.DS_Store
```

Not: Repo'nun README/örnek varlıkları gerekiyorsa küçük, lisansı temiz, anonim örnek GLB'yi ayrıca ekleyin; yukarıdaki genel fotoğraf ignore satırlarını test fixture'ı için gerekiyorsa daraltın.

## 11. Paket/komut kurulum planı

### Kişi 3 — Windows RTX5070 AI ortamı

Önce GPU, Windows sürümü, CPU, disk doğrulanır. FaceVerse V4 README ve requirements.txt okunur; repoda belirtilen Python sürümü (Python 3.9) esas alınır.

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
```

PyTorch doğrulaması:

```powershell
python -c "import torch; print('torch',torch.__version__,'runtime',torch.version.cuda,'cuda_available',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

FaceVerse V4 deposu:

```powershell
git clone --depth 1 https://github.com/LizhenWangT/FaceVerse_v4.git
cd FaceVerse_v4
Get-Content README.md
Get-Content requirements.txt
```

Ardından depoda pinlenmiş gerekli bağımlılıkları kurun. README'den ayrı belirtilen sürümleri körlemesine overwrite etmeyin. Proje dokümanında Python 3.9, PyTorch 2.5.1 / torchvision 0.20.1, MediaPipe 0.10.20, Pillow 10.2.0, OpenCV 4.10.0.84 ve Cython 3.0.11 tabanlı kurulum yer alıyor; repo requirements ile uyuşmazlık varsa gerçek repo/lockfile önceliklidir. Model/checkpoint dosyalarını resmi README'de belirtilen kaynaktan indirin; indirme URL'si ve lisansı ayrıca `docs/licenses.md` dosyasına not edin.

```powershell
python -c "import torch, cv2, mediapipe, PIL; print('imports ok')"
python -m pip check
python run.py --help
```

`run.py` gerçek repo CLI'sini `--help` ile kontrol etmeden parametre tahmin etmeyin. Demo komutunu README'deki resmi örnekten kopyalayın. Windows için önceden derlenmiş Sim3DR extension yoksa MSVC derlemesini 30 dakikalık kapıyla sınırlayın; daha fazla harcamayın.

GPU bellek gözlemi:

```powershell
nvidia-smi -l 1
```

İlk testte 1 görüntü, sonra 3 görüntü sequential. 8GB VRAM sınırını aşmamak için batch size=1, gereksiz debug render kapalı, mümkünse model warm-up bir kez ve `torch.inference_mode()`.

### Kişi 1 — Ubuntu geometry/API ortamı

Bu makineye FaceVerse ağırlığı kurmak zorunlu değil. Önce disk alanını düzeltin.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install numpy==1.26.4 scipy==1.14.1 trimesh==4.5.3 pillow==10.2.0 fastapi uvicorn python-multipart
```

### Kişi 2 — M1 Mac frontend

Node 22 LTS kullanın; proje içinde `.nvmrc` sabitleyin.

```bash
nvm install 22
nvm use 22
mkdir -p apps
cd apps
npm create vite@5.4.14 web -- --template react-ts
cd web
npm install
npm install three@0.170.0 @react-three/fiber@8.17.10 @react-three/drei@9.117.3
npm run dev -- --host 0.0.0.0
```

Örnek GLB'yi public assets içine koyun ve API gelmeden viewer + slider state'i çalıştırın. Paket versiyonlarını `package-lock.json` ile commit edin.

### FastAPI çalıştırma

Windows inference host üzerinde repo root'tan:

```powershell
python -m uvicorn services.api.main:app --host 0.0.0.0 --port 8000
```

LAN'da firewall 8000 portunu yalnız yerel özel ağ için açın. Frontend'de API URL'ini `.env.local`/runtime config üzerinden değiştirin. `0.0.0.0` yalnız server bind adresidir; tarayıcı endpoint'i makinenin LAN IP'si olacaktır.

### Frontend build

```bash
npm run build
```

Üretilen `dist/` klasörünü FastAPI static mount ile servis edin veya sunum öncesi aynı ağda dev server'dan açın. Tek API host tercih edilir.

## 12. Test ve kalite kapıları

| Ne | Kabul ölçütü | Sahibi |
|---|---|---|
| Model inference | En az bir test görselinden gerçek kişisel mesh; dosya açılıyor; süre/RAM/VRAM kaydı | Kişi 3 |
| 3-view kullanımı | 3 poz girdisi işlenmiş; landmark reprojection raporu veya açık fallback | Kişi 3 |
| Personal texture | Fotoğraftan UV doku; göz/kaş/dudak/ciltte kişiye ait detaylar; görünür seam kontrolü | Kişi 3 |
| Mesh integrity | Face/vertex count korunur; NaN/Inf=0; normals geçerli; delik/çatlak yok | Kişi 1 |
| Slider geometry | 6 slider 0 dışı değerde gerçek geometry değiştirir; 0'da orijinal; komşu yüz kontrollü | Kişi 1 + Kişi 2 |
| Slider latency | Yerel update <100 ms hedef; her tool için ölçülür | Kişi 1/2 |
| Viewer | 360° rotate/zoom; altı kamera görünümü; aynı framing | Kişi 2 |
| Compare | Side-by-side + curtain; önce/sonra aynı kamerada | Kişi 2 |
| Export | GLB tekrar yüklenir, texture görünür; JSON tüm parametreleri içerir | Kişi 2 |
| K1 hidden rehearsal | Gerçek yükleme start'tan edit-ready modele <10 dk | Tüm ekip; lider onaylar |
| Presentation | 5 dk içinde demo, lisans ve sınırlamalar açıklanır | Kişi 1 |

### Ölçülecek süreler

- `t0`: kullanıcının ilk fotoğrafı upload başlatması.
- `t1`: validation bitti.
- `t2`: landmark/pose bitti.
- `t3`: mesh inference/fit bitti.
- `t4`: personal UV texture hazır.
- `t5`: GLB viewer'da loaded + slider'lar etkin.
- Toplam resmi karşılaştırma: `t5 - t0`.

Sadece model çıkarma süresini değil, upload + texture + GLB + browser loading süresini de görünür kılın. Hidden test ekran kaydında desktop saat görünsün. Cache sadece aynı job'un ara aşamaları için; hidden test fotoğrafı için önceki subject modelini tekrar kullanmak yasak/yanıltıcıdır.

## 13. Hata/fallback matrisi

| Sorun | İlk müdahale | Sınır |
|---|---|---|
| V4 kurulum/checkpoint takıldı | Hata sınıfını belirle; Python ABI/extension/CUDA ayır; 16:45 gate'e kadar tek çözüm dene | Uzayan compiler kurulumuna kapılma |
| GPU OOM | batch=1, input küçült, FP16 uygunsa, tek inference, boş GPU belleği | çözünürlük kalite etkisini kaydet |
| Doku iyi değil | front + 45° projeksiyon, görünürlük ve view-angle ağırlıklarını iyileştir | sentetik texture'ı gerçek fotoğraf texture'ı gibi tanıtma |
| Nose profile kötü | optional profile varsa ekle; 45° landmark'larıyla lokal refinement | burnu generic ortalamaya çekme |
| Kamera/ölçek farklı | canonical transform ve landmark alignment; scale metadata kontrol | mm iddiası uydurma |
| Mesh deform bozuluyor | weight falloff azalt, ROI maskesi/anchor düzelt, normals recompute | topolojiyi/remesh'i değiştirme |
| Frontend API bekliyor | mock JSON/GLB ile devam; endpoint contract sabit | AI pipeline gelene kadar UI durmasın |
| LAN API yok | aynı makinede localhost / offline local GLB fallback ve manuel import | hidden testte önceden hazırlanmış GLB kullanılmış gibi gösterme |
| GLB texture kayıp | GLTFExporter materyal ve texture test; gerekirse OBJ+MTL+PNG | dışa aktarılan dosyayı tekrar yükleyip kontrol et |

## 14. 24 saatlik takvim — gerçek saatlerle

Başlangıç referansı 5 Aralık 14:46 kabul edilmiştir. Kod dondurmaya 21 saat 44 dakika vardır. Zaman dilimi Europe/Istanbul.

| Zaman | Kişi 1 | Kişi 2 | Kişi 3 | Kapı / çıktı |
|---|---|---|---|---|
| 14:46–15:16 | Donanım/disk check, repo, sözleşme taslağı | Vite/R3F, örnek GLB viewer | RTX5070 check, Python 3.9, repo/checkpoint/lisans | Herkes kendi lane'inde başlar; no meeting-only |
| 15:16–16:46 | API skeleton + nose coordinate/mask prototipi | OrbitControls + 6 camera + mock slider | İlk tek-görsel inference ve mesh örneği | İlk 2 saat: inference kanıtı, viewer, API contract, 1 deformation |
| 16:46–18:30 | API endpoints + mesh validator | 6 slider UI, state history | 3 foto validation/landmark, multi-view plan | AI fallback karar kapısı; Kişi 3'ün V4 pipeline'ı kanıtlanmış olmalı |
| 18:30–20:30 | 6 deformation + calibration metadata | Before/after side-by-side + curtain | Personal UV projection ve GLB texture | Tam bir subject'in edit-ready sonucu |
| 20:30–22:30 | Windows API ile entegrasyon, job status | API upload/status/result integration | inference adapter + metadata output | Fotoğraf → GLB → viewer E2E #1 |
| 22:30–01:00 | geometri, export ve edge-case QA | viewer, responsive polish, undo/reset | texture seam/nose likeness/VRAM optimizasyonu | E2E #2; gerçek süre ölçümü |
| 01:00–05:00 | ana entegrasyon nöbeti; ölçüm/diff opsiyonel | performans/karşılaştırma QA, paketleme | optional profiles/video yalnız P0 stabil ise; K2/K3 deneme | P0 kilitlenir; ek özellikler yalnız ana hattı bozmuyorsa |
| 05:00–08:00 | K1/K2/K3 prova koordinasyonu, hata listesi | altı görünüm/compare/export regression | her subject sequential benchmark | K1 <10 dk; K2/K3 başarı yüzdesi raporlanır |
| 08:00–10:30 | lisans/privacy README, demo akışı | UI hardening, offline fallback | AI pipeline freeze, deterministic output | demo branch aday sürümü |
| 10:30–11:30 | clean start/rebuild, tüm modülleri birleştir | frontend build, no console errors | model warmup/inference repeatability | release candidate ve checksum |
| 11:30–12:00 | dosya listesi, tag hazırlığı, sunum | final 5–7 slayt görseli/pafta varsa | checkpoint/model path doğrulama | yeni özellik yok; upload hazırlığı |
| 12:00–12:30 | yalnız blocker; tag/hash; teslim kontrol | viewer test, screen record hazırlığı | GPU hazır, input path hazır | **12:30 CODE FREEZE** |
| 12:30–13:00 | K1 hidden test başlat/izle; clock kaydı | ekranda kullanıcı akışı ve kamera | K1 inference; süre içinde K2/K3 | her subject <=10 dk; recording 13:00'e kadar yükle |
| 13:00–13:30 | portal dosyalarını kontrol, konuşma hazırlığı | demo UI/backup build | model dosyaları/export kontrol | sunum dosyası hazır |
| 13:30 sonrası | en fazla 5 dk sunum | canlı demo operatörü | AI/teknik sorular | problem→yöntem→sonuç→sınır/lisans |

### İlk 30 dakika — kesin görev

**Kişi 1:** `nvidia-smi`, `free -h`, `df -h /`; repo aç; `integration` branch; `model.schema.json` ve `changes.schema.json` taslağı; backend health endpoint.  
**Kişi 2:** React TS app oluştur; örnek textured GLB aç; döndür/zoom çalışır; repo'ya sadece kendi klasörünü commit et.  
**Kişi 3:** Windows CPU/GPU/disk bilgisi; Python3.9; FaceVerse V4 kod ve checkpoint kaynak kontrolü; ilk fotoğraftan mesh çıkarma denemesi.  

### İlk iki saat — zorunlu checkpoint (16:46)

- [ ] Mac M1 üzerinde örnek GLB döner, zoom olur.
- [ ] RTX 5070 üzerinde AI modelinden gerçek mesh çıkar veya fallback kararı verilmiştir.
- [ ] Repo'da koordinat/sözleşme herkesçe aynı kullanılır.
- [ ] Burun ROI için en az bir gerçek geometry displacement gösterilmiştir.
- [ ] API `/health` cevap verir.
- [ ] Model/lisans belirsizlikleri `docs/licenses.md` içinde yazılıdır.

16:46'da V4 inference hâlâ yoksa Kişi 3 kurulum denemelerini kesip takım lideriyle fallback kararını alır. Kişi 2 frontend'i bekletilmez.

## 15. Demo ve jüri anlatımı

Önerilen 5 dakikalık akış:

1. **0:00–0:30 — Problem:** tek fotoğraf/2D rötuş 3D burun ve alt görünümü göstermez.
2. **0:30–1:15 — Girdi:** front, right45, left45; kalite/landmark akışı; optional video varsa bonus.
3. **1:15–2:15 — Model:** kişiye ait dokulu mesh, hangi model nerede kullanıldı, üç görüntünün katkısı.
4. **2:15–3:20 — Slider:** kemer, tip projection, tip rotation, tip width, alar width, bridge width; gerçek mesh displacement.
5. **3:20–4:20 — Önce/sonra:** six camera presets, side-by-side, curtain, export.
6. **4:20–5:00 — Teknik ve dürüst sınırlamalar:** inference süresi, GPU, lisans beyanı, mm-scale estimation, “tıbbi sonuç garantisi değil”.

Jüri sorularına hazırlanın: neden bu model, kişiye ait burun nasıl korundu, mm nasıl kalibre edildi, lisanslar, görüntülerin korunması, darboğaz ve geliştirme alanı.

## 16. Gizlilik, kullanım hakkı ve güvenli demo

Resmî yarışma belgesine göre gönüllülerin yüz fotoğrafları, videoları ve onlardan türetilen 3D modeller yalnız etkinlik için kullanılmalı; paylaşılmamalı, internete yüklenmemeli ve etkinlik sonunda silinmeli. Bu gönüllü verileri portföyde gösterilemez. Proje kaynak kodu/arayüz/modellerinin yarışmada geliştirilen kısmının kullanım hakkı Pro Sicht'e ait; takım kendi çalışmalarını portföyde gösterebilir ancak gönüllü yüz verileri/3D modeller istisnadır. Üçüncü taraf lisansları yine geçerlidir.

Uygulama için:

- Fotoğrafları Git'e veya herkese açık storage'a koymayın.
- Public URL üretmeyin; local/LAN ve kontrollü geçici klasör kullanın.
- En azından açık rıza/aydınlatma ekranı ve “simülasyon tıbbi sonuç garantisi değildir” bildirimi olsun.
- Ham fotoğraf ve ara çıktıları etkinlik sonrası silme prosedürü yazın.
- KVKK açısından fotoğraf otomatik olarak biyometrik veri sayılmaz; belirli tekniklerle kişiyi tekil tanıma/doğrulama amacıyla işlemek biyometrik veri niteliğini doğurabilir. Ancak fotoğraf ve ondan üretilen tanınabilir yüz modeli yine kişisel veri hassasiyeti taşır. Bu projede ihtiyatlı şekilde onay, erişim kısıtı ve silme uygulayın.
- Yarışma içi MVP'yi klinik karar, tanı veya ameliyat sonucu tahmini olarak tanıtmayın.

---

## 17. Resmî dosyalar ve bağımsız teknik kaynaklar

### Yüklenen yarışma kaynakları

- **Hackathon_3D_Burun_Yarisma_Raporu.pdf:** özellikle s. 2–8 gereksinimler/teknik yaklaşım, s. 9–10 puanlama, s. 11 teslim ve gizli test takvimi, s. 12 gizlilik/kullanım hakkı, s. 13 jüri soruları.
- **Yapay Zekâ Destekli 3D Burun Estetiği Simülasyon Sistemi.pdf:** rekonstrüksiyon, 3DMM, burun anatomisi, mesh deformation, texture, veri, donanım ve aşamalı yol haritası.
- **Pro Sicht deck URL:** `https://deck.prosicht.com/v/12gii1pd2r#araclar` — sayfa denendi; slayt metinleri/araçlar tarayıcı çıktısında okunabilir olarak açılmadı. İçeriği tahmin ederek bu plana eklemedim. Sunumu tarayıcıda sizde açıp farklı/ek şart varsa resmi rapora göre teyit edin.

### Doğrulama bağlantıları

- FaceVerse V4 repo: https://github.com/LizhenWangT/FaceVerse_v4
- FaceVerse original repo: https://github.com/LizhenWangT/FaceVerse
- FLAME project/license: https://flame.is.tue.mpg.de/
- DECA repo/license: https://github.com/YadiraF/DECA
- MICA repo: https://github.com/Zielon/MICA
- MediaPipe Face Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
- Three.js GLTFExporter: https://threejs.org/docs/#examples/en/exporters/GLTFExporter
- FFHQ dataset page: https://github.com/NVlabs/ffhq-dataset
- KVKK biyometrik veri rehberi/duyurular: https://www.kvkk.gov.tr/

**Sorumluluk:** Bu belge teknik yarışma planıdır, hukuki görüş veya tıbbi cihaz uygunluk değerlendirmesi değildir. Model ve checkpoint lisansını indirilen her dosya özelinde yeniden doğrulayın.
