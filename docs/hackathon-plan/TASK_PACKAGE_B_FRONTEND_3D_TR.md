# TASK PACKAGE B — KİŞİ 2 / FRONTEND & 3D GRAPHICS
## React · TypeScript · Three.js / React Three Fiber · Viewer · Compare · Export

**Makine:** Apple Silicon M1 Mac  
**Sorumluluk:** sadece `apps/web/`  
**İlk çalışma:** AI pipeline hazır olmasını beklemeden sample GLB + mock API ile başla.

---

## 1. Hedef

Kullanıcının üç fotoğrafı yükleyebildiği, işlem durumunu gördüğü, kişiye özel dokulu GLB'yi açıp döndürebildiği, altı burun slider'ını gerçek mesh deformation state'ine bağladığı, önce/sonra karşılaştırdığı ve GLB + JSON dışa aktarabildiği bir web arayüzü üret.

Sen AI modeli, backend veya burun maskesi üretmiyorsun. Backend/mesh sözleşmesini Kişi 1'den al; ilk gün mock data ile geliştir. Viewer, gerçek GLB geldiğinde yalnız URL ve metadata değiştirerek çalışmalı.

## 2. Bilgisayar kontrolü ve setup

```bash
system_profiler SPHardwareDataType SPStorageDataType
sysctl -n hw.memsize
sw_vers
df -h /
node --version
npm --version
```

Node 22 LTS kullan. Projede `.nvmrc` oluştur.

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

Node kurulumu yoksa M1 uyumlu nvm/Node kurulumunu kullan; CUDA/PyTorch kurma. `package-lock.json` repo'ya commit et.

## 3. Dosya sahipliği

```text
apps/web/
├── public/
│   └── demo/                         # lisansı temiz sample GLB
├── src/
│   ├── app/
│   │   ├── App.tsx
│   │   └── routes.tsx
│   ├── components/
│   │   ├── PhotoUpload.tsx
│   │   ├── ProcessingStatus.tsx
│   │   ├── ModelViewer.tsx
│   │   ├── CameraPresets.tsx
│   │   ├── NoseControls.tsx
│   │   ├── BeforeAfter.tsx
│   │   └── ExportPanel.tsx
│   ├── three/
│   │   ├── Scene.tsx
│   │   ├── CameraRig.ts
│   │   ├── ModelLoader.tsx
│   │   ├── DeformationBridge.ts
│   │   └── exportGlb.ts
│   ├── api/
│   │   ├── client.ts
│   │   └── mock.ts
│   ├── state/
│   │   └── simulationStore.ts
│   ├── types/
│   │   └── contracts.ts
│   └── styles/
└── package.json
```

`services/`, `ai/`, `geometry/` klasörlerine dokunma. Shared contract değişikliği gerekiyorsa Kişi 1'e haber ver; local type'ları onun JSON schema'sıyla aynı tut.

## 4. İlk iki saatlik kabul hedefi (16:46)

- [ ] React sayfası açılıyor.
- [ ] Sample textured GLB yükleniyor.
- [ ] OrbitControls ile 360° döndürme ve zoom çalışıyor.
- [ ] Altı kamera preset'i var.
- [ ] Slider UI değer değişimini state'te tutuyor.
- [ ] AI/API gelmeden mock mode'da tüm ekranlar gösterilebiliyor.

## 5. Kullanıcı akışı

1. Upload ekranında üç zorunlu slot: Ön, Sağ çapraz 45°, Sol çapraz 45°.
2. İsteğe bağlı slotlar: Sağ profil, Sol profil, 5–10 sn video.
3. Dosya türü/boyutu ve slot boşluğu kontrolü; kullanıcıya anlaşılır uyarı.
4. “Model oluştur” ile `POST /api/v1/reconstruct`.
5. `job_id` geldikten sonra `GET /api/v1/jobs/{id}` polling (ör. 700–1000 ms, job ready/failed olunca durdur).
6. Ready olduğunda result endpoint'ten GLB/metadata al; viewer aç.
7. Slider paneli, six camera presets, compare, reset/undo.
8. Orijinal GLB, modified GLB ve JSON dışa aktarma.

UI'da şunlar açıkça yazsın: “Bu çıktı estetik önizlemedir; gerçek cerrahi sonucu garanti etmez.” Eğer ölçek kalibre değilse slider etiketi “mm (tahmini)” olsun.

## 6. Altı slider'ın arayüz değerleri

| ID | Etiket | Min | Max | Birim | Referans kamera |
|---|---|---:|---:|---|---|
| `dorsal_hump_mm` | Burun sırtı kemeri | -4 | +2 | mm | Sağ/sol profil |
| `tip_projection_mm` | Burun ucu çıkıklığı | -4 | +4 | mm | Profil / alt |
| `tip_rotation_deg` | Burun ucu kalkıklığı | -15 | +15 | ° | Profil |
| `tip_width_mm` | Burun ucu genişliği | -3 | +1 | mm | Ön / alt |
| `alar_width_mm` | Kanat tabanı genişliği | -4 | +2 | mm | Ön / alt |
| `bridge_width_mm` | Burun sırtı genişliği | -2 | +2 | mm | Ön |

Slider hareketi gerçek vertex displacement'ını Kişi 1'in geometry modülünden veya backend'in verdiği morph/weight contract'ından alacak. Sadece UI'da sayının değişmesi yeterli değildir.

## 7. 3D viewer gereksinimleri

### Scene

- GLTFLoader ile binary `.glb` yükle.
- Kişi 3'ün mesh coordinate convention'ını Kişi 1'den al: `RH_Y_UP_Z_FORWARD`.
- Modelin pivot/center/scale düzeltmesini loader'da yalnız bir kez yap.
- OrbitControls: rotate, zoom, pan; slider kontrolü sırasında kamera target sabit.
- Işıklar: modelin dokusunu okunur gösteren yumuşak ambient + key/fill. PBR materyali bozmamak için aşırı renkli light kullanma.
- Loading progress ve error fallback.

### Altı kamera

```ts
const cameraPresets = {
  front:       { position: [0, 0, 3.0], target: [0, 0, 0] },
  right45:     { position: [-2.1, 0, 2.1], target: [0, 0, 0] },
  rightProfile:{ position: [-3.0, 0, 0], target: [0, 0, 0] },
  left45:      { position: [2.1, 0, 2.1], target: [0, 0, 0] },
  leftProfile: { position: [3.0, 0, 0], target: [0, 0, 0] },
  bottom:      { position: [0, -2.7, 0.15], target: [0, 0, 0] }
};
```

Bunlar sadece başlangıç koordinatıdır; FaceVerse modelinin yönü ve burun önü doğru kalibre edildikten sonra düzelt. `right/left` X yönünü kişi bazında doğrula. Aynı preset before ve after viewport'larında birebir eşit olmalı.

Tool click -> referans view'a geç. Kamera transition 200–350ms olabilir, ani snap da kabul edilir; tool state'i değişmesin.

## 8. Önce / sonra karşılaştırması

### Side-by-side

- Baseline GLB ve edited mesh aynı camera state'e bağlanır.
- Her ikisinin `position`, `quaternion`, `zoom`, `target`, `aspect` eşitliği korunur.
- “ÖNCE” / “SONRA” etiketi sürekli görünür.

### Curtain

İki model aynı viewport'ta aynı transform ile render edilir; bir vertical divider ile bir modelin görünür clip alanı değişir. Divider sürüklenebilir olmalı. Kullanıcı perde çizgisini hareket ettirirken iki modelin kamera/zoom'u ayrışmamalı.

Süre kısıtında tam WebGL stencil/clipping karmaşıksa iki synchronized canvas ve overlay clip kullan. Ancak before/after pencerelerinin hizası test edilmeden teslim etme.

## 9. Slider state, Reset ve Undo

Store state minimum:

```ts
type NoseParameters = {
  dorsal_hump_mm: number;
  tip_projection_mm: number;
  tip_rotation_deg: number;
  tip_width_mm: number;
  alar_width_mm: number;
  bridge_width_mm: number;
};
```

- Slider `onChange` -> shared state.
- Mesh update mümkünse local Three.js buffer attribute veya Kişi 1'in geometry function bridge'inden; her drag event'te HTTP inference çağrısı yok.
- `Reset`: 6 parametre 0.
- `Undo`: önceki parametre snapshot stack; slider drag sırasında her pixel için değil, drag commit'te snapshot.
- `Redo` şart değil; süre kalırsa.
- Slider'ın sıfır değeri baseline geometry ile aynı olmalı.

## 10. Backend entegrasyonu

`src/api/client.ts` şu fonksiyonları sunsun:

```ts
uploadReconstruction(files: {
  front: File; right45: File; left45: File;
  rightProfile?: File; leftProfile?: File; video?: File;
}): Promise<{ job_id: string; status: string }>;

getJob(jobId: string): Promise<JobStatus>;
getJobResult(jobId: string): Promise<ReconstructionResult>;
```

Endpoints:

- `POST ${API_BASE}/api/v1/reconstruct`
- `GET ${API_BASE}/api/v1/jobs/${jobId}`
- `GET ${API_BASE}/api/v1/jobs/${jobId}/result`

Mock mode bir environment flag ile seçilsin. Final testte gerçek API kullanılmalı; mock sonucu gerçek hidden-test sonucuymuş gibi göstermeyin.

## 11. GLB + JSON export

Three.js `GLTFExporter` binary output kullan. `parseAsync(scene, { binary: true })` akışıyla `.glb` üret; texture/material ve mesh attribute'larının dışa çıktığını test et. Baseline export, hiç deforme edilmemiş model olmalı. Modified export, current slider state'ini içermeli.

JSON içine:

- `schema_version`
- `subject_id` (test kodu; gerçek isim yok)
- `model_id`
- `coordinate_system`
- `scale.unit`, `mm_to_world`, `scale.source`
- altı tool parameter ve birimler
- `created_at`
- `app_version`

Tekrar yükleme testi: export edilen GLB'yi temiz viewer sahnesine yükle; texture görünür; face/vertex count geçerli.

## 12. Performans ve test

- 3D display hedefi: 30 FPS veya üstü modern laptopta; Mac M1 üzerinde actual FPS ölç.
- Slider hedef gecikmesi: <100 ms; DevTools performance/console timestamp ile ölç.
- GLB boyutunu gereksiz yüksek texture çözünürlüğü ve fazla polygon ile şişirme.
- Console'da `NaN`, WebGL warning, CORS hatası bırakma.
- 6 camera view'da modelin kesilmediğini ve nose'un görünür olduğunu kontrol et.

Çalıştır:

```bash
npm run dev -- --host 0.0.0.0
npm run build
```

## 13. Teslim / handoff

| Saat | Beklenen teslim |
|---|---|
| 15:16 | Vite app + GLB loaded/rotating |
| 16:46 | 6 cameras + mock sliders |
| 18:30 | all six slider UI + shared state + reset/undo |
| 20:30 | side-by-side + curtain |
| 22:30 | real API upload/job/result integration |
| 01:00 | GLB/JSON export + full E2E |
| 05:00 | P0 UI freeze; bugfix only |
| 10:30 | production build, regression |
| 12:30 | code freeze; final UI ready |

Son handoff mesajında Kişi 1'e şu bilgileri gönder: branch/commit, build komutu, API env değişkeni, GLB URL expectation, hangi özellikler tamam, bilinen buglar, slider latency/FPS ve export test durumu.
