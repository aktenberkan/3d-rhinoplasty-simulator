# Ölçek kalibrasyonu karar raporu

Durum: teknik tasarım kararı; bu görevde kalibrasyon fonksiyonu, sözleşme, geometri veya üretim metadata'sı değiştirilmedi. İnceleme tarihi: 5 Aralık 2026. Ölçek `unit: mm_estimated`, `mm_to_world: null`, `source: pending_calibration` olarak kalır.

## Karar

Mevcut teslimle **otomatik ve kişiye özel güvenilir kalibrasyon hazır değil**. Hackathon MVP'de varsayılan null politika korunmalı; beş mm kontrolü kilitli kalmalı. Derece tabanlı tip rotasyonu, geometri korumaları altında ayrı kullanılabilir.

Koşullu ilk tercih, aynı kişiye ait **gerçek ölçülmüş fiziksel mesafe ile doğrulanmış aynı iki mesh noktasını** eşleştirmektir. Uygun örnek, tanımı ve çekim koşulları eşleşen ölçülmüş IPD'dir. Uzun bir referans aralığı, aynı mutlak nokta hatasının göreli etkisini azaltır; fakat ölçüm ve model correspondence'ı doğrulanmadan bu üstünlük geçerli sayılmaz. Yalnız sayı girilmesi kalibrasyon kanıtı değildir. Mevcut altı burun landmark'ı IPD sağlamaz; göz correspondence'larının modelden export'a doğrulanması eksik iştir.

Kullanıcı ölçümü veya doğrulanmış correspondence yoksa ortalama IPD, varsayılan iris çapı, model boyutu ya da `mm_to_world=1.0` ile otomatik açma yapılmamalı. Açıkça seçilmiş bir nüfus varsayımı gelecekte ayrı bir tahmin modu olarak incelenebilir; bu MVP kararı onu uygulamaz ve önerilen varsayılan yapmaz.

## İncelenen kanıtlar ve sınırları

| Kaynak | Doğrulanan bilgi | Kanıtlamadığı şey |
|---|---|---|
| Yerel özel baseline GLB, maskeler, landmark ve rekonstrüksiyon metadata'sı | Canonical frame, aynı baseline'a bağlı indeksler, altı burun landmark'ı ve null ölçek | Ölçülmüş fiziksel mesafe veya doğrulanmış göz-pupil export indeksleri |
| Yerel gerçek QA raporları | Sıfır kimliği, ±15° rotasyon/export, geometri ve koruma sonuçları | Kalibre mm deformasyonları |
| Upstream FaceVerse V4, `19c67cc4d7234b1ea7d55a185a2cb55fd49bb877` | Model koordinatları, göz noktalarının kaynak eşlemesi ve kamera hesabı | Bu kişinin fiziksel mm doğruluğu |
| Person 3 kaynak kodu, `cef930e606abba283cd2c3390d3ca3a154920ed4` | Adapter/export/landmark üretimi ve ölçek politikası | Daha önce üretilmiş özel çıktının kesin adapter commit'i; bu kod snapshot'ı o çıktının sürümüymüş gibi sunulmaz |

Upstream kaynaklar, özel çıktı metadata'sında kayıtlı gerçek upstream commit üzerinden okundu. Model `.npy` dosyası incelenen repository, yapılandırılmış veya adapter'ın varsayılan konumlarında bulunmadı; yeni model indirilmedi veya inference çalıştırılmadı. Dolayısıyla model binary'sindeki somut göz vertex ID'leri yeniden hesaplanmış gibi raporlanamaz. Git'e kişi koordinatı, kişisel mesh hash'i, ölçüm, özel görüntü, ham QA raporu veya tam yerel dosya yolu eklenmez.

### Koordinat ve ölçek zinciri

[Upstream `init_faceverse`](https://github.com/LizhenWangT/FaceVerse_v4/blob/19c67cc4d7234b1ea7d55a185a2cb55fd49bb877/faceversev4/FaceVerseModel_torch.py#L60), `meanshape`, `idBase` ve `exBase` değerlerini 100'e böler. [Person 3 `to_export_frame`/`build_mesh`](https://github.com/aktenberkan/3d-rhinoplasty-simulator/blob/cef930e606abba283cd2c3390d3ca3a154920ed4/ai/mesh_export.py), canonical çıktıyı 100 ile çarpar ve `(x,-y,-z)` dönüşümü uygular. Bu, modelin sayısal temsil ölçeğini geri getirir; kişiye ait fiziksel bir ölçüm yapmaz. İşaret dönüşümü mesafeyi değiştirmez. Kalibrasyon mesafesi, nihai immutable **exported baseline** üzerinde ölçülmeli; aynı dönüşüm/ölçek ikinci kez uygulanmamalıdır.

[Upstream `FaceVerseRecon`](https://github.com/LizhenWangT/FaceVerse_v4/blob/19c67cc4d7234b1ea7d55a185a2cb55fd49bb877/faceversev4/FaceVerse_networks.py#L191) varsayılan `camera_distance=10`, `focal=1000`, `center=128` kullanır; `from_coeffs` projeksiyonu crop kutusuna geri taşır. Bunlar kullanıcının telefonu için ölçülmüş kamera intrinsics/extrinsics değildir. Piksel koordinatı veya bbox ölçeği tek başına fiziksel referans oluşturmaz.

“roughly mm-sized, not calibrated” ifadesi [proje adapter metadata'sındaki](https://github.com/aktenberkan/3d-rhinoplasty-simulator/blob/cef930e606abba283cd2c3390d3ca3a154920ed4/ai/reconstruct.py) bir açıklamadır. Upstream'in bu kişi için metrik doğruluk garantisi olarak yorumlanamaz. 100 ile çarpılması veya insan kafasına benzer sayısal boyut da `mm_to_world=1.0` için kanıt değildir.

### Hangi göz correspondence'ı gerçekten var?

- [Upstream `kpts_for_train`](https://github.com/LizhenWangT/FaceVerse_v4/blob/19c67cc4d7234b1ea7d55a185a2cb55fd49bb877/faceversev4/FaceVerseModel_torch.py#L27), `fvd['keypoints_mediapipe']` ve bu dizinin `[468,473]` girdilerini açıkça kullanır. `get_lms` bu kaynak vertex eşlemesiyle çalışır. `get_vs_lms` ayrıca sağ göz için 468–472 ve sol göz için 473–477 gruplarına göz rotasyonu uygular. Bunlar **MediaPipe landmark konumlarıdır**; aynı sayıları doğrudan exported GLB vertex ID'si olarak kullanmak yanlıştır.
- [Upstream `run.py`](https://github.com/LizhenWangT/FaceVerse_v4/blob/19c67cc4d7234b1ea7d55a185a2cb55fd49bb877/run.py#L71) ve [Person 3 `FaceVerseRunner.detect`](https://github.com/aktenberkan/3d-rhinoplasty-simulator/blob/cef930e606abba283cd2c3390d3ca3a154920ed4/ai/faceverse_adapter.py), 473/468 noktalarını göz köşelerine göre normalize edilen pupil ofsetlerinde kullanır. Bu normalize edilmiş 2D ofsetler mm ölçüsü değildir. Adapter `ViewFit.lms2d` içinde görüntü noktalarını tutar; mevcut özel `landmarks.json` göz noktalarını dışarı vermez.
- [MediaPipe Iris açıklaması](https://chuoling.github.io/mediapipe/solutions/iris.html), 468 yüz noktasına 10 iris noktası eklenerek 478 nokta çıktığını belirtir. Iris noktası, kodun “pupil” etiketi ve fiziksel ölçümde kullanılan pupil merkezi aynı endpoint tanımını garanti etmez. Eşdeğerlik ve bakış/çekim koşulları ayrıca doğrulanmalıdır. Iris çapı varsayımından derinlik kestirimi de kişiye ait ölçümle karıştırılmamalıdır.
- Upstream `get_eye_centers`, göz segmentlerinin ortalamasını hesaplar. Bu eyeball rotasyon merkezi, görünür pupil/iris merkeziyle aynı nokta değildir; otomatik IPD referansı olarak kullanılamaz.
- [Person 3 `ai/multiview.py`](https://github.com/aktenberkan/3d-rhinoplasty-simulator/blob/cef930e606abba283cd2c3390d3ca3a154920ed4/ai/multiview.py) içindeki `IOD=(33,263)` yorumda açıkça **dış göz köşeleri** olarak tanımlanır ve NME normalizasyonunda kullanılır. Dış kantus mesafesini ölçülmüş pupil-pupil IPD ile eşlemek hatalıdır.
- [Person 3 `landmark_vertices` ve `MP_NOSE`](https://github.com/aktenberkan/3d-rhinoplasty-simulator/blob/cef930e606abba283cd2c3390d3ca3a154920ed4/ai/nose_masks.py), teslim edilen altı burun noktasını tanımlar. Göz köşeleri, pupil/iris merkezleri veya fiziksel referans mesafesi mevcut teslimin parçası değildir.

Export sırasında baş ve gözler tek primitive'e birleştirilir; UV seam kopyaları eklenir. Kaynak bir `i` vertex'i için ait olduğu segment doğrulandıktan sonra temel eşleme `exported_index = segment.start + (i - segment.faceverse_start)` şeklindedir; bu formül ilk kaynak vertex bloğunun sırasını koruyan `build_mesh` kodundan gelir. Göz segment başlangıçlarını, kaynak model ID'sini veya seam kopyalarını tahmin etme. Person 3 gerçek `.npy` eşlemesini, çıktı segment kayıtlarını ve reloaded vertex koordinatlarını doğrulamalıdır. Bu görev yeni göz landmark'ı veya schema alanı eklemez.

## Matematik: katsayının yönü

Aynı anatomik endpoint'ler için baseline mesafesi `D_world = ||V_a - V_b||`, gerçek ölçüm `L_mm` olsun:

```text
mm_to_world = c = D_world / L_mm          [world unit / mm]
requested_delta_world = parameter_mm * c
world_to_mm = 1 / c                      [mm / world unit]
```

`c` ile tersini karıştırma. `D_world` ve `L_mm` sonlu ve pozitif olmalı; bu kontroller tek başına ölçüm güvenilirliğini kanıtlamaz. Mesh, kamera ve maskeler yeniden ölçeklenmez; katsayı deformation sınırında kullanılır ve baseline kimliğine bağlanır. Baseline/model/endpoint değişirse önceki kalibrasyon yeniden doğrulanmalıdır.

Bağımsız küçük ölçüm hataları varsayımında birinci mertebe göreli belirsizlik `sigma_c/c ≈ sqrt((sigma_D/D_world)^2 + (sigma_L/L_mm)^2)` olur. Bu bir tasarım hata modeli, ölçülmüş güven aralığı değildir. Yanlı landmark konumu, gaze farkı veya rekonstrüksiyon distorsiyonu bu basit bağımsızlık varsayımını bozabilir. Tek katsayı, modelin bölgesel/anizotropik şekil hatasını düzeltmez.

## Yöntem karşılaştırması

| Yöntem | MVP uygulanabilirliği | Varsayılan otomatik uygulamama nedeni |
|---|---|---|
| Gerçek kullanıcı-referans mesafesi + aynı mesh endpoint'leri | Koşullu ilk tercih; ölçüm ve eksik göz eşlemesi gerekir | Ölçüm tanımı/kalitesi ve exported correspondence henüz doğrulanmış değil |
| Bilinen boyutlu nesne + geometrisi doğrulanmış fotoğraf/kamera | Yeni kontrollü çekim ve kamera/referans doğrulamasıyla mümkün | Perspektif ve yüz/nesne derinlik farkı tek fotoğrafta sahte mm kesinliği yaratır |
| Popülasyon ortalaması / varsayılan anatomi | Ancak açık opt-in, belirsiz tahmin modu olarak ileride incelenebilir | Kişiye özel fiziksel ölçüm değildir; otomatik açma yanıltıcıdır |
| Modelin sayısal boyutu / “roughly mm-sized” | Kalibrasyon yöntemi olarak reddedildi | Dış fiziksel referans veya doğruluk kanıtı yok |

### 1. Gerçek ölçülmüş referans

**Gereken girdi ve model bilgisi:** Aynı kişinin tanımı açık ölçüm değeri, mm birimi, ölçüm yöntemi/kaynağı, koşulları ve varsa belirsizliği; aynı endpoint'lerin exported canonical baseline'da doğrulanmış indeksleri/koordinatları. IPD seçilirse ölçülen uzak/yakın veya bakış koşulu ile fit'teki koşul uyuşmalı. Kullanıcı beyanı, doğrulanmış ölçümle eşit güven düzeyinde işaretlenmemeli. Başka bir fiziksel mesafe ancak aynı tanımda ölçülüp eşlenebiliyorsa kullanılabilir; burun landmark isimlerinin varlığı ölçümü otomatik güvenilir kılmaz.

**Formül:** `c = D_world / L_mm`. Bağımsız birkaç eşleşmiş referans varsa aday ortak skaler en küçük kareler çözümü `c = sum(w_j * L_j * D_j) / sum(w_j * L_j^2)` olabilir; ağırlıklar uydurulmaz, referansların bilinen belirsizliğine dayanır. Tutarsız residual'lar tek katsayıyla gizlenmemelidir.

**Hata kaynakları:** Yanlış kişi/birim veya endpoint tanımı; ölçüm tekniği; kafa pozu, göz bakışı/konverjansı; iris-pupil ayrımı; kapama/parlama; template/fitting sapması; export indeks kayması ve float32 yuvarlaması. Fiziksel ölçüm doğru olsa bile modelin burun bölgesi aynı doğrulukta olmayabilir.

**Uygulanabilirlik ve UX:** En küçük kontrollü geliştirme yolu; ancak bu görevde eksik model-binary/export göz doğrulaması tamamlanmış değildir. Ölçüm alanı açık seçimle açılmalı, boş/uygunsuz durumda tahminle doldurulmamalı. Girilen değer, yöntem ve “ölçüm/tahmin” durumu kullanıcıya görünmeli.

**Kullanım sınırı ve otomatik olmama gerekçesi:** QA'dan geçmiş, kişiye bağlı estetik önizleme ölçeği; klinik hassasiyet iddiası yok. Gerçek referans ve aynı endpoint kanıtı olmadan `calibrated_reference` yazılamaz. Kabul/red toleransları ve bağımsız doğrulama protokolü geliştirme verisiyle önceden belirlenmelidir; bu rapor doğrulanmamış sayısal hassasiyet eşiği üretmez.

### 2. Fotoğrafta bilinen boyutlu fiziksel nesne

**Gereken girdi ve model bilgisi:** Gerçek boyutu bilinen, görünür ve düz referans; yüzle ilişkili konumu; lens/çekim ayarları; gerekiyorsa kamera intrinsics, distorsiyon ve nesne pozu; görüntü ile mesh arasında aynı endpoint correspondence'ı. Rastgele fotoğraftaki nesnenin boyutunu veya derinliğini tahmin etme.

**Formül ve perspektif:** Referansın boyutu `L_ref`, görüntü uzunluğu `p_ref`; eşleşmiş yüz aralığı `p_face` olsun. Paralel ve aynı derinlikte frontal düzlem varsayımında `L_face ≈ (p_face/p_ref)*L_ref`, ardından `c=D_world/L_face`. Farklı derinliklerde pinhole ilişkisi `p=fL/Z` nedeniyle oran ayrıca `Z_face/Z_ref` çarpanı gerektirir. Bu derinlikler bilinmiyorsa sonuç yaklaşık kalır. Kamera intrinsics, perspektif ve lens distorsiyonu bağımsız olarak ele alınmalıdır; [OpenCV kamera modeli](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html) bu ayrımları açıklar.

**Hata kaynakları:** Referansın yüz düzleminden uzakta olması, tilt/foreshortening, fisheye/distorsiyon, crop/resize sonrası intrinsics uyumsuzluğu, piksel endpoint hatası ve model yüzeyinin düzlemsel olmaması. Homografi tek başına düzlem dışındaki burun veya pupil derinliğini çözmez.

**Uygulanabilirlik ve UX:** Ek kontrollü fotoğraf, referans yerleştirme yönergesi ve kalite/tekrar çekim adımı gerekir. Mevcut sıradan üç fotoğraf akışına otomatik eklenebilen bir garanti değildir; birinci yönteme göre entegrasyon maliyeti daha yüksek.

**Kullanım sınırı ve otomatik olmama gerekçesi:** Kamera/referans geometrisi doğrulanırsa dış referans kalibrasyonu adayıdır; aynı düzlem yalnız varsayılıyorsa açıkça yaklaşık ölçek olarak kalır. Kullanıcıya görünmeyen perspektif varsayımıyla `calibrated_reference` kullanılamaz. Kontrolsüz nesne/telefon fotoğrafından otomatik katsayı çıkarılması MVP varsayılanı olmamalıdır.

### 3. Popülasyon öncülü veya varsayımsal ölçü

**Gereken girdi ve model bilgisi:** Kullanıcının açık opt-in seçimi; kaynaklı ve sürümlenmiş bir öncül mesafe `mu_mm`, belirsizliği ve aynı endpoint tanımı; doğrulanmış mesh endpoint'leri. Bu raporda herhangi bir ortalama IPD/iris boyutu veya varsayılan sayı seçilmedi.

**Formül:** `c_est = D_world / mu_mm`. Öncül dağılımın ve model mesafesinin belirsizlikleri sonuçta taşınmalıdır. Sabit model/iris ortalamasıyla bir mesafe tahmini yapmak kişinin gerçek ölçüsünü gözlemek değildir.

**Hata kaynakları:** Kişisel anatominin popülasyon ortalamasından farkı, kaynak grubunun temsil sınırı, endpoint/gaze uyuşmazlığı ve şekil fit hatası. Daha fazla ondalık basamak bu belirsizliği azaltmaz.

**Uygulanabilirlik ve UX:** Teknik olarak basit, ürün açısından yanıltılma riski yüksek. Ancak kullanıcı açıkça “varsayımsal ölçek” modunu seçerse ve gerçek ölçümden ayrı görünürse ileride değerlendirilebilir; bu görevde uygulanmaz. Önceden seçili kutu veya sessiz fallback kabul edilmez.

**Kullanım sınırı ve otomatik olmama gerekçesi:** Kişiye özel ölçüm/klinik sonuç olarak sunulamaz. Olası gelecekteki modda `source: estimated_ipd_assumption`, `unit: mm_estimated`, gerçek kullanılan öncül/kaynak ve belirsizlik açıklaması `notes` içinde korunmalı. Default hâlâ null olmalıdır.

### 4. Modelin yaklaşık boyutu

**Gereken kanıt:** Fiziksel mm biriminin model ve kişisel fitting boyunca korunduğunu kanıtlayan model-spesifik ölçüm/validasyon gerekir; mevcut kod ve metadata bunu sağlamıyor.

**Formül durumu:** Böyle bir kanıt olmadan `c=1` veya başka sabit için geçerli bir kalibrasyon formülü yoktur. Upstream `/100` ile export `*100` dönüşümünün birbirini götürmesi yalnız koordinat normalizasyonudur.

**Hata ve UX etkisi:** Model öncülü, kişi fit'i ve görüntü ölçeği fiziksel boyutla karıştırılırsa bütün mm slider'ları yanlış kesinlik verir. “Yaklaşık model birimi” etiketini “ölçülmüş mm” diye değiştirmek kabul edilemez. Uygulanabilirlik ve kabul edilebilir sınır: kalibrasyon olarak reddedilir; yalnız açıkça mesh-unit diye etiketlenen geometri araştırma/stres testinde koordinat birimi olarak kullanılabilir. MM slider'larını kullanıcıya aktif ölçüm gibi sunamaz. Bu yol varsayılan otomatik yöntem olarak reddedilmiştir.

## Güvenli mimari ve sonraki iş sınırı

Bu bölüm uygulama talimatı değil, sonraki değişikliğin review planıdır:

1. Ölçüm kaynağı, endpoint tanımı, yöntem/çekim koşulu, belirsizlik ve baseline bağı özel yerel kanıtta izlenebilir olmalı. Kişiye ait ölçü/koordinatlar herkese açık Git'e girmez.
2. Pozitif katsayı ancak doğrulanmış kullanıcı-referans kalibrasyonu veya açıkça seçilmiş, kaynaklı ve belirsizliği gösterilen tahmin ile önerilebilir. Gerçek referans için `calibrated_reference`; IPD öncülü için `estimated_ipd_assumption`; `other` hiçbir zaman uydurma katsayı için kaçış yolu değildir.
3. Mevcut `scale.unit`, `mm_to_world`, `source`, `notes` alanları korunur. `notes`, kaynağı ve yöntemi açıklamalı; varsayımı ölçüm gibi göstermemeli. Sözleşmedeki pozitif/sıfır olmayan kontroller fiziksel doğruluğun kanıtı sayılmaz.
4. Katsayı orijinal exported baseline'a göre hesaplanır; mesh yeniden ölçeklenmez veya maskeler yeniden indekslenmez. Farklı model, endpoint veya yeniden fit sonrası önceki katsayı otomatik taşınmaz.
5. Null durumda beş mm slider'ı disabled/kalibrasyon gerekli olmalı; eski nonzero state modele uygulanmış gibi gösterilmemeli veya export'ta gerçekleşmiş sonuç olarak sunulmamalı. Derece rotasyonu ayrı kalır. Attenuation varsa nominal talep ile uygulanan alan ayrımı görünür olmalı.
6. Kalibrasyon sonrası beş mm kontrolünün uçları, 27 gerçek mm genişlik kombinasyonu, mask/anchor davranışı, topology/UV/texture/material ve export/reload yeniden test edilmeli. Geometri korumaları ve `ScaleUnavailable` zayıflatılmaz.

### Person 3'ten gerekenler

- Kullanılacak model binary sürümü/checksum bağlamında `keypoints_mediapipe` göz/iris girdilerinin gerçek kaynak vertex eşlemesi; keypoint indeksini exported vertex ID'si diye kullanmadan doğrulama.
- Her endpoint'in anatomical/optical anlamı, tarafı, gaze/ifade koşulu ve dedektörün gerçekten verdiği güvenilirlik bilgisi; yoksa confidence uydurmadan eksik olduğunu belirtme.
- Kaynak vertex → head/eye segment → exported baseline vertex eşlemesi; seam kopyalarıyla karışmadığına dair reloaded koordinat ve parça kontrolü. Kişisel veriler özel kalır.
- Aynı iki noktanın görüntüdeki ve canonical mesh'teki uyuşmasına yönelik QA; göz rotasyon merkezlerinin pupil merkezleri yerine kullanılmadığının doğrulanması.
- Ölçümden bağımsız kontrol/residual raporu ve modelin bölgesel hata sınırları. Mevcut altı burun landmark kontratına bu görevde yeni nokta eklenmez; sonraki değişiklik ekipçe incelenir.

### Person 2'den gerekenler

- İleride review edilirse açık “fiziksel referans gir” akışı: ölçüm değeri/birimi, mesafe tanımı, kaynak/yöntem ve koşul bilgisi; otomatik varsayılan sayı yok.
- Null durumda kilitli mm araçları ve anlaşılır kalibrasyon açıklaması; derece rotasyonu için ayrı kontrol.
- Gerçek ölçüm, yaklaşık öncül ve nominal fakat attenuated talebin ayrı gösterimi. “mm (tahmini)” etiketi gerçek ölçüm doğruluğu garantisi değildir.
- Sadece tam pair-aware + triangle-safety davranışını port etme; constant signed displacement kısayolu yok. Bu görev frontend kodu yazmaz.

## MVP için sonuç

Şu anki çıktıdan güvenilir bir katsayı çıkarıldığı iddia edilemez. Gerçek ölçüm ve doğrulanmış exported göz endpoint'leri sağlanırsa **birinci yöntem**, dış referansa dayanması ve kontrollü kapsamı nedeniyle önerilir. Bu önkoşullar hackathon içinde sağlanamıyorsa doğru teslim, null ölçek + kilitli beş mm kontrolü + geometrik olarak doğrulanmış derece rotasyonu ve dürüst mesh-unit araştırma QA'sıdır. Yaklaşık model boyutu veya nüfus öncülüyle bu engel sessizce aşılmamalıdır.
