# TASK PACKAGE C — KİŞİ 3 / AI & COMPUTER VISION
## RTX 5070 · FaceVerse V4 · MediaPipe · Multi-view · Personal Texture · Mesh Export

**Makine:** Windows laptop, NVIDIA RTX 5070 Laptop GPU, 8 GB VRAM; driver 621.47  
**Sahip olduğun dosyalar:** `ai/`, AI benchmark scripts  
**Kanonik AI + FastAPI host:** bu Windows makinesi (ilk tercih)  
**Önemli:** Modelin çalıştığını checkpoint + gerçek fotoğraf + gerçek mesh çıktısıyla kanıtlamadan “tamam” deme.

---

## 1. Hedef

Ön, sağ 45° ve sol 45° fotoğraflardan kişiye benzeyen, burun geometrisi kişiye özel ve fotoğraflardan gerçek doku alan bir düzenlenebilir head mesh üret. Kişi 1'in FastAPI servisine adapter ver; Kişi 2'nin beklediği GLB ve metadata'yı tanımlı şemayla teslim et.

Sen frontend yazmıyorsun ve burun slider motorunu sahiplenmiyorsun. Senin çıktın: `baseline.glb`, texture, landmarks, nose-region mapping/mask support, reconstruction metadata ve süre ölçümü.

## 2. Donanım kontrolü (ilk 10 dakika)

PowerShell:

```powershell
nvidia-smi
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
Get-CimInstance Win32_ComputerSystem | Select-Object @{N='RAM_GB';E={[math]::Round($_.TotalPhysicalMemory/1GB,1)}}
Get-Volume | Select-Object DriveLetter,FileSystemLabel,@{N='FreeGB';E={[math]::Round($_.SizeRemaining/1GB,1)}},@{N='TotalGB';E={[math]::Round($_.Size/1GB,1)}}
Get-ComputerInfo | Select-Object WindowsProductName,WindowsVersion,OsBuildNumber
py -0p
```

- 8 GB VRAM'e göre batch size 1.
- RTX 5070'in notebook TGP/performansı bilinmiyor; nvidia-smi log ve actual latency raporla.
- 32 GB RAM beyanını PowerShell çıktısıyla doğrula.
- Model ve checkpoint için yeterli disk alanı olduğundan emin ol.

## 3. Model kararı: FaceVerse V4'i 30 dakikalık kapıyla doğrula

Birincil aday: https://github.com/LizhenWangT/FaceVerse_v4

Repo açıklamasına göre ResNet50 encoder 621D parametre üretir; single image/folder/video akışına sahiptir. Repo, RTX 3060 Laptop GPU'da 480p webcam için 25 FPS üzeri bildirmiş. Bu değer senin RTX5070 için garanti değildir.

### Kurulum

Python 3.9 bekleniyor; önce depoyu oku:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
git clone --depth 1 https://github.com/LizhenWangT/FaceVerse_v4.git
cd FaceVerse_v4
Get-Content README.md
Get-Content requirements.txt
```

PyTorch 2.5.1 + torchvision 0.20.1 CUDA 12.4 wheel ilk deneme seçeneği:

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
```

Repo requirements dosyasında sabitlenen sürümleri kontrol et. Gerekli bağımlılıkları depodaki kurulum yönergesine göre kur. Dokümanda görünen referans sürümler: `mediapipe==0.10.20`, `Pillow==10.2.0`, `opencv-python==4.10.0.84`, `Cython==3.0.11`; ancak resmi requirements/README ile çelişirse önce gerçek repo sürümüne uy.

GPU ve import testi:

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m pip check
python -c "import cv2, mediapipe, PIL; print('imports ok')"
python run.py --help
```

Model checkpoint ve landmark task dosyalarını README'nin verdiği gerçek kaynaktan indir. Repoda/download sayfasında bulunmayan URL üretme. Çalışma klasörüne al ama Git'e commit etme. Windows için README'de varsa önceden derlenmiş `Sim3DR_Cython.cp39-win_amd64.pyd` kullan. Yoksa compiler/extension hatasına 30 dakikadan fazla harcama; hata sınıfını ve fallback kararını Kişi 1'e gönder.

`run.py` bayraklarını `--help` ve README'den doğrula; hatırladığın/tahmin ettiğin CLI parametresiyle komut çalıştırma.

### GPU VRAM izleme

```powershell
nvidia-smi -l 1
```

İlk inference'ta:

- Tek fotoğraf ve tek subject.
- Batch 1.
- 480–512 px civarı test çözünürlüğü (modelin beklediği input şekline uy).
- Inference warmup'ı ayrı ölç.
- `torch.inference_mode()`; FP16 ancak mesh kalite/texture output bozulmuyorsa.
- Her aşamanın elapsed time, max VRAM ve peak system RAM değerini kaydet.

## 4. Lisans kontrolü — dosya bazında

Ayrı satırlara kaydet:

| Bileşen | Kod lisansı | Ağırlık/checkpoint | Eğitim verisi/provenance | Durum |
|---|---|---|---|---|
| FaceVerse V4 | Repo MIT olarak beyan edilmiş | İndirilen dosyanın ayrı koşulunu doğrula | README'nin belirttiği FaceVerse/FFHQ ve diğer kaynakları kaydet | Checkpoint hakkı netleşmeden ticari serbest deme |
| FaceVerse original | Repo BSD-2 | Dosya bazında kontrol | Kaynak veri / model kartı | MIT V4 ile karıştırma |
| MediaPipe | Apache 2.0 (library) | Model bundle/task asset koşulunu kontrol | Google model card/source | Dokümanda belirt |
| FLAME (fallback/template) | FLAME 2023 Open özel koşulu ile eski sürümler farklı | İndirilen model dosyasının sürümü ve terms | Model site terms | `FLAME2023 Open` ile FLAME2020/2017'yi aynı lisans sayma |
| DECA/MICA | Projeye göre non-commercial/model dependency | Ağırlık ayrı | Training data | Pro Sicht ürünleşme hakkı için riskli; ana hat değil |

FaceVerse V4 kaynak kodunun MIT olması, indirilen checkpoint ve training data kullanım haklarını otomatik olarak MIT yapmaz. FFHQ veri sayfası CC BY-NC-SA koşullarına sahiptir; bu durum checkpoint'in hukuki statüsünü tek başına belirlemez ama provenance riski doğurur. `docs/licenses.md` için: gerçek indirme URL'si, file checksum, repository commit, model dosyası license text veya “license not stated / organizer clarification required” yaz.

Organizasyon izin vermedikçe “bu ağırlığı ticari üründe kullanabiliriz” deme. Yarışma projesinin Pro Sicht'e devredilen hakları da üçüncü taraf lisanslarını geçersiz kılamaz.

## 5. Sahip olduğun dosyalar

```text
ai/
├── faceverse_adapter.py
├── preprocess.py
├── landmark_detector.py
├── multiview.py
├── texture_projection.py
├── quality.py
└── README.md
scripts/
├── benchmark_inference.py
└── inspect_mesh.py
```

Sadece `ai/` ve kendi benchmark scriptlerine commit yap. Kişi 1'in `services/`, `geometry/`; Kişi 2'nin `apps/web/` dosyalarını değiştirme.

## 6. Fotoğraf validation + landmark

Zorunlu dosyalar: front, right45, left45. Opsiyonel right/left profile ve video.

`preprocess.py`:

- image readable / dimensions / orientation / color space;
- face count = 1;
- blur metric (Laplacian variance baseline; threshold test set üzerinde tune edilecek);
- exposure/lighting rough check;
- expected yaw: front≈0°, right45/right-profile corresponding signed yaw, left45/left-profile opposite; left/right sign convention bir kere tanımla;
- aligned/cropped preview ve reason code.

`landmark_detector.py`:

- MediaPipe Face Landmarker 478 pts veya FaceVerse'in resmi landmark çıktısı;
- canonical landmarks: nasion, pronasale, subnasale, alare_left/right, columella;
- raw pixel coordinates + normalized coordinates + confidence/visibility;
- output `landmarks.json`.

Kullanıcıya mesaj örneği: “Yüz tam görünmüyor. Lütfen gözlüksüz, alnınız açık ve kameraya dönük yeni bir fotoğraf yükleyin.” Teknik trace UI'ya gönderilmez.

## 7. Multi-view reconstruction

`faceverse_adapter.py` tek sorumluluk: V4 girişlerini al, gerçek repo inference fonksiyonunu çağır, parametre/mesh/texture/pose çıktısını normalize edilmiş bir iç yapıya dönüştür. Repository API'sini okumadan kendi fonksiyon isimleri uydurma.

`multiview.py`:

1. Her fotoğraf için yüz ROI ve landmarks al.
2. Kamera/pose estimate'lerini canonical frame'e dönüştür.
3. Fit quality/confidence score oluştur (landmark reprojection residual, face crop/blur quality).
4. Model her fotoğraf için shape/identity coeff üretiyorsa yalnızca aynı kimlik parametrelerini confidence-weighted optimize/aggregate et. Pose/expression/light/translation her görüntü için ayrı kalmalı.
5. Model yalnız mesh veriyorsa: vertex topology/index aynı değilse vertex average yapma. En iyi fit'i base olarak al; diğer iki görünümü landmark residual ve nose-region correspondence refine etmek için kullan.
6. Output mesh, input view residuals ve failure warnings kaydet.

**Üç fotoğrafı sisteme vermek tek başına multi-view fusion değildir.** Kodun üç görüntünün hangisini nerede kullandığını gösteren kısa log üretmesi gerekir.

## 8. Nose geometry preservation

MediaPipe landmark'larını FaceVerse mesh vertex'leri ile eşlemek için:

- 3D projection/canonical coordinate kullan; yalnız 2D nearest pixel'e göre eşleme yapma.
- `nose_regions.json` içinde her anatomik landmark'ın mesh vertex index / barycentric face id / coordinate bilgisini tut.
- Nasal bridge, tip, alar L/R, subnasale ve columella ROI maskesini üret.
- FaceVerse mesh'in burun yüzeyinin kişiye özgü şeklini koru; deformation maskesini yalnız seçili tool için uygula.
- Kişi 1'in geometry modülü vertex masks/landmarks contract'ını kabul edecek.

Beklenen output:

```json
{
  "coordinate_system": "RH_Y_UP_Z_FORWARD",
  "landmarks": {
    "nasion": {"vertex_or_face_ref": "...", "xyz": [0,0,0]},
    "pronasale": {"vertex_or_face_ref": "...", "xyz": [0,0,0]},
    "subnasale": {"vertex_or_face_ref": "...", "xyz": [0,0,0]},
    "alare_left": {"vertex_or_face_ref": "...", "xyz": [0,0,0]},
    "alare_right": {"vertex_or_face_ref": "...", "xyz": [0,0,0]},
    "columella": {"vertex_or_face_ref": "...", "xyz": [0,0,0]}
  },
  "region_masks": {
    "dorsal_hump": "nose_regions.npz:dorsal_hump",
    "tip": "nose_regions.npz:tip",
    "alar_left": "nose_regions.npz:alar_left",
    "alar_right": "nose_regions.npz:alar_right",
    "bridge": "nose_regions.npz:bridge"
  }
}
```

Yukarıdaki `vertex_or_face_ref` örnek alanıdır; mesh correspondence üretmeden boş string'i geçerli koordinat gibi bırakma.

## 9. Fotoğraflardan kişisel UV doku

Resmî yarışma, kişinin ten/kaş/göz/dudak dokusunun kendi fotoğraflarından gelmesini bekliyor. Yalnızca learned/template texture kullanmak yeterli değil.

`texture_projection.py`:

1. FaceVerse mesh UV map'i ve her fotoğrafın camera intrinsics/extrinsics'ini al.
2. Her UV texel/mesh face için görünürlük test et (camera projection + z-buffer/backface check).
3. Görüş yönü (camera-to-normal), mesafe/poz, sharpness ve exposure quality ile weighting.
4. Front view: frontal yüz, kaş, göz, dudak; right/left45: yanak/nasal side; profile varsa burun profil alanını tamamla.
5. Weighted blend + seam feathering; color balance ile kamera arası color cast'i düzelt.
6. Görünmeyen bölgelerde model prior/texture fill. Generated fill'i gerçek fotoğraftan gelmiş diye işaretleme.
7. `albedo.png` veya GLB içine embed edilen texture üret; UV/material doğru referanslansın.

Acceptance:

- Göz/kaş/dudak kişiye benzer konum ve renklerde görünür.
- Dikiş izleri / double features / smeared nose minimize edilir.
- Texture yüzeyde doğru yerde; aynalanmış/ters UV yok.
- GLB'yi başka viewer'a taşıyınca texture kaybolmaz.

## 10. GLB + metadata teslimi

Per subject output:

```text
outputs/K1/
├── original.glb
├── albedo.png                 # embedded ise yine debug copy tut
├── landmarks.json
├── nose_regions.json
├── reconstruction_metadata.json
├── quality_metrics.json
└── timings.json
```

`reconstruction_metadata.json` minimum:

```json
{
  "subject_id": "K1",
  "model_name": "FaceVerse V4",
  "model_repo_commit": "<actual-commit> ",
  "weights_file": "<filename>",
  "weights_sha256": "<actual-sha256>",
  "coordinate_system": "RH_Y_UP_Z_FORWARD",
  "source_views": ["front", "right_45", "left_45"],
  "texture_source": "projected_user_photos",
  "scale": {"unit": "mm_estimated", "mm_to_world": null, "source": "pending_calibration"},
  "license_status": "weights_license_requires_confirmation"
}
```

Hash üret:

```powershell
Get-FileHash path\to\weights.pth -Algorithm SHA256
```

Kişi 1'in backend adapter'ı için Python callable imzasını net ver:

```python
reconstruct_subject(
    front_path: str,
    right_45_path: str,
    left_45_path: str,
    right_profile_path: str | None = None,
    left_profile_path: str | None = None,
    video_path: str | None = None,
    output_dir: str = "outputs/K1",
) -> dict
```

Gerçek V4 internal API'si farklıysa wrapper içinde uyarla; servis sözleşmesi değişmesin.

## 11. Benchmark

Her aşama için `timings.json`:

```json
{
  "validation_ms": 0,
  "landmarks_ms": 0,
  "model_warmup_ms": 0,
  "inference_front_ms": 0,
  "inference_right45_ms": 0,
  "inference_left45_ms": 0,
  "multiview_fit_ms": 0,
  "texture_ms": 0,
  "glb_export_ms": 0,
  "total_backend_ms": 0,
  "peak_vram_mb": 0,
  "peak_ram_mb": 0
}
```

K1 için total süre hidden testte browser'da model “ready and editable” görünene kadar ölçülecek; backend ölçümü yardımcıdır. 10 dakikanın üstündeyse pipeline release candidate değildir.

## 12. Komutlar ve çıktı kabulü

Repo root'tan model setup ve CLI'yi tamamladıktan sonra:

```powershell
python -m pip check
python scripts/benchmark_inference.py --input path\to\sample.jpg --output outputs\smoke
python scripts/inspect_mesh.py outputs\smoke\original.glb
```

Bu scriptler implement edilecek; script argümanları kodda tanımlı olmalı. FaceVerse'in kendi README demo komutunu ilk inference için kullan; ardından adapter testini yap.

Kabul kriterleri:

- [ ] RTX5070 CUDA visible.
- [ ] Checkpoint gerçekten açılıyor; model load hatası yok.
- [ ] Bir fotoğraftan gerçek mesh export.
- [ ] Üç fotoğraf input'u hiçbiri kullanılmadan atlanmıyor; multi-view katkısı metadata/log'da görülür.
- [ ] Texture gerçekten user-photo projection yolundan geliyor.
- [ ] Mesh face/vertex order sabit; GLB load oluyor.
- [ ] Nose landmarks ve region masks üretiliyor.
- [ ] Kişi 1'in backend adapter'ına uyuyor.
- [ ] Inference + texture + export süreleri kaydediliyor.
- [ ] Model/checkpoint/license bilgileri `docs/licenses.md` için hazır.

## 13. 30 dakikalık fallback kapısı

- **15:16–15:46:** GPU/Python/checkpoint erişimi ve repo setup.
- **15:46–16:46:** ilk gerçek mesh inference ve output inspection.
- **16:46:** V4 hâlâ çalışmıyorsa derin debugging'i durdur. Takım liderine:
  - tam hata log'u,
  - denenen Python/PyTorch/CUDA sürümü,
  - VRAM/disk,
  - checkpoint erişim durumu,
  - hangi extension/build aşamasında takıldığı
  ilet ve fallback kararını birlikte alın.

Maksimum 30 dakika C++ build/Visual Studio extension sorununa ayrılır. Yeni bir ağır model (VGGT/NeRF vb.) indirerek takımı riske atma.

## 14. Teslim takvimi

| Saat | Teslim |
|---|---|
| 15:16 | hardware + environment facts + model/license source |
| 16:46 | first real mesh inference, elapsed/VRAM |
| 18:30 | 3-view alignment/landmarks + nose mapping ilk versiyon |
| 20:30 | actual photo-projected UV texture + GLB |
| 22:30 | FastAPI callable adapter |
| 01:00 | full subject end-to-end output, quality/timing logs |
| 05:00 | P0 AI pipeline freeze, K1 rehearsal |
| 08:00 | reproducible inference, model license README facts |
| 10:30 | clean run + output validation |
| 12:00 | checkpoint loaded/warm; no new model changes |
| 12:30 | code freeze |

Kişi 1'e her handoff'ta branch/commit, model path, callable signature, GLB sample path, landmark/region mask path, timing, VRAM/RAM, license status, known issues ve exact run command gönder.
