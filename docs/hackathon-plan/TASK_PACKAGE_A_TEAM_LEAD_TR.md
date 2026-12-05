# TASK PACKAGE A — KİŞİ 1 / TEAM LEAD
## Mimari · Backend · Nose Geometry · Entegrasyon · QA

**Gönderilecek kişi:** Kişi 1 (takım lideri)  
**Makine:** Ubuntu RTX 4050 + MacBook Air M4  
**Teslim sahibi:** Kişi 1  
**Birincil entegrasyon adresi:** Windows RTX 5070 üzerinde çalışan tek FastAPI host

---

## 1. Görevin

Üç geliştiricinin aynı sözleşmeyle ilerlemesini sağla. Backend ve burun deformasyon modülünü yaz. AI pipeline'ını sen baştan geliştirmeye çalışma; Kişi 3'ün `ai/` modülünü FastAPI'ye bağla. Kişi 2'nin frontend'ini gerçek GLB ile entegre et. Kod dondurmadan önce gizli testin Kişi 1 girişinden başlatılabileceği ve tek başına uçtan uca çalıştığı doğrulansın.

## 2. Bilgisayar görevi

### Ubuntu RTX 4050

Kullanım: geometry, FastAPI kodu, mesh validation, CPU test, integration.

Şu an root'ta yaklaşık 7.4 GB boş alan var; model kurulumunu burada yapma. Önce kontrol et:

```bash
nvidia-smi
free -h
cat /sys/fs/cgroup/memory.max 2>/dev/null || true
df -h /
df -i /
python3 --version
nvcc --version 2>/dev/null || true
```

Gerekirse güvenle alan aç (ne sildiğini kontrol et):

```bash
pip cache info
pip cache purge
sudo apt clean
```

Model checkpoint'i için 15–20 GB serbest yer sağlayamıyorsan 4050'yi yalnız servis/geometri geliştirme makinesi olarak bırak.

### MacBook Air M4

Kullanım: koordinasyon, Git, dokümantasyon, browser QA, sunum ve yedek demo.

```bash
system_profiler SPHardwareDataType SPStorageDataType
sysctl -n hw.memsize
sw_vers
df -h /
```

## 3. Sahip olduğun dosyalar

```text
services/api/main.py
services/api/routes.py
services/api/schemas.py
services/api/storage.py
geometry/landmarks.py
geometry/nose_regions.py
geometry/deform.py
geometry/calibration.py
shared/contracts/model.schema.json
shared/contracts/changes.schema.json
scripts/validate_mesh.py
scripts/benchmark.py
docs/architecture.md
docs/licenses.md
docs/privacy.md
README.md
```

Kişi 2'nin `apps/web/` ve Kişi 3'ün `ai/` dosyalarını doğrudan değiştirme. İhtiyaç varsa Issue/PR ile iste.

## 4. İlk 30 dakika

1. Repo oluştur / clone et; `main`, `integration` dallarını aç.
2. `shared/contracts/` içinde koordinat ve JSON sözleşmesini yaz.
3. `services/api/main.py` ile `/health` ayağa kaldır.
4. Windows host IP ve frontend API URL'ini takımla paylaş.
5. `geometry/deform.py` için `basePositions + weights + parameters` imzasını sabitle.

Örnek local environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install numpy==1.26.4 scipy==1.14.1 trimesh==4.5.3 pillow==10.2.0 fastapi uvicorn python-multipart
```

## 5. Ortak veri sözleşmesi

Canonical coordinate: `RH_Y_UP_Z_FORWARD`; Y yukarı, Z burun/yüz önüne, X sağ-sol. Bir kere sabitle; AI adapter farklı koordinatta mesh döndürürse transform'u yalnız adapter'da yap.

`model.schema.json` minimum:

```json
{
  "schema_version": "1.0",
  "model_id": "K1-original-v1",
  "coordinate_system": "RH_Y_UP_Z_FORWARD",
  "mesh": {"url": "/files/K1/original.glb", "vertex_count": 0, "face_count": 0},
  "texture": {"url": "/files/K1/albedo.png", "source": "projected_user_photos"},
  "landmarks": {"url": "/files/K1/landmarks.json"},
  "scale": {"unit": "mm_estimated", "mm_to_world": null, "source": "pending_calibration"}
}
```

`changes.schema.json` minimum alanlar:

```json
{
  "schema_version": "1.0",
  "subject_id": "K1",
  "coordinate_system": "RH_Y_UP_Z_FORWARD",
  "scale": {"unit": "mm_estimated", "mm_to_world": null, "source": "pending_calibration"},
  "modifications": {
    "dorsal_hump_mm": 0,
    "tip_projection_mm": 0,
    "tip_rotation_deg": 0,
    "tip_width_mm": 0,
    "alar_width_mm": 0,
    "bridge_width_mm": 0
  }
}
```

`mm_to_world` doğrulanmadan uydurma bir sabite bağlama. Üç sıradan telefon fotoğrafından mutlak ölçek bilinemez; canonical model scale veya IPD varsayımı varsa kaynağıyla kaydet. UI “mm (tahmini)” demeli.

## 6. Backend API

Tek FastAPI app. Kişi 3'ün `ai/faceverse_adapter.py` fonksiyonunu dependency injection veya sade import ile çağır. Redis/Celery/DB/microservice ekleme.

Endpoint'ler:

- `GET /health`
- `POST /api/v1/reconstruct` — zorunlu `front`, `right_45`, `left_45`; opsiyonel `right_profile`, `left_profile`, `video`.
- `GET /api/v1/jobs/{job_id}` — state ve elapsed.
- `GET /api/v1/jobs/{job_id}/result` — baseline GLB + metadata URL'leri.
- `GET /files/{path}` — sadece `outputs/` altındaki whitelist edilmiş dosyaları servis et.

Status: `queued`, `validating`, `reconstructing`, `texturing`, `ready`, `failed`. Hatalarda `code`, `stage`, kullanıcı dilinde `message`.

Başlangıç komutu (repo root):

```bash
python -m uvicorn services.api.main:app --host 0.0.0.0 --port 8000
```

Kanonik host Windows RTX5070. Backend kodunu Linux/M4 üzerinde yazabilirsin ama final testte Windows host üzerinde çalıştırılmalı. LAN firewall port 8000'i sadece özel ağ için açın.

## 7. Burun deformation engine

`geometry/deform.py` şu API'yi sunsun:

```python
apply_nose_modifications(
    base_vertices: np.ndarray,
    faces: np.ndarray,
    region_masks: dict[str, np.ndarray],
    parameters: dict[str, float],
    mm_to_world: float,
) -> np.ndarray
```

- `base_vertices` hiç değiştirilmez.
- Her slider hareketinde tüm aktif parametreleri baz mesh üzerinden yeniden uygula; önceki deformed mesh üzerinde accumulate etme.
- `region_masks` vertex bazlı [0..1] yumuşak ağırlıklar.
- En yakın anatomical landmarks: nasion, pronasale, subnasale, alare_left/right, columella.
- Tool maskelerini Kişi 3'ün mesh vertex order'ına göre üret. Topoloji / vertex order uymazsa maskeyi körlemesine kullanma.

| Parametre | Resmî aralık | Geometri davranışı |
|---|---:|---|
| `dorsal_hump_mm` | −4…+2 | Profil ridge noktasını anterior/normal yönde değiştir; radix ve tip'e yumuşak falloff |
| `tip_projection_mm` | ±4 | Pronasale çevresinde Z displacement; alar/subnasale ankraj |
| `tip_rotation_deg` | ±15° | Tip ROI'yi subnasale/alar base pivot çevresinde sagittal eksende döndür |
| `tip_width_mm` | −3…+1 | Tip lobule sağ/sol X yönlerinde simetrik |
| `alar_width_mm` | −4…+2 | Alare L/R'yi simetrik lateral/medial kaydır |
| `bridge_width_mm` | ±2 | Dorsal bridge yan vertex'lerini X yönünde simetrik değiştir |

Yumuşak falloff:

```python
# distance: vertex'in ROI merkezine/surface'a uzaklığı
# r_inner < r_outer
x = np.clip((r_outer - distance) / (r_outer - r_inner), 0.0, 1.0)
w = x * x * (3.0 - 2.0 * x)  # smoothstep
```

- Normalleri recompute et.
- Face topology, UV ve vertex order sabit kalsın.
- ROI dışı yüzde 0/çok küçük ağırlık; yüzün geri kalanını kilitle.
- Simetrik araçlarda sağ/sol ağırlık eşleşmesi kontrol edilsin.
- `0` parametreleri orijinal vertex'leri aynen geri üretmeli.

## 8. Test kabul kriterleri

- [ ] `/health` 200 döner.
- [ ] `/reconstruct` üç fotoğraf olmadan 400 ve açıklayıcı hata verir.
- [ ] Job status ilerler; hata durumunda process çökmez.
- [ ] Geometri testinde her tool non-zero parametrede nose ROI vertex'lerini değiştirir.
- [ ] 0 parametrede `max(abs(new-base)) < 1e-7` (floating point toleransına göre).
- [ ] Nose dışındaki yüz alanında unintended movement kabul edilen eşik altında.
- [ ] NaN/Inf yok; vertex/face sayısı değişmiyor.
- [ ] Aynı parametre seti tekrarında aynı geometri elde edilir.
- [ ] Modified GLB export tekrar açılabiliyor.
- [ ] Slider update <100 ms hedef (CPU'da benchmark kaydı tut).

Önerilen test:

```bash
python -m pytest -q
python scripts/validate_mesh.py outputs/K1/original.glb
python scripts/benchmark.py --case sliders
```

Test scriptleri henüz yoksa minimal pytest ile başlayın; zaman baskısında tüm kapsamı değil P0 davranışını doğrulayın.

## 9. Entegrasyon takvimi / teslimler

| Deadline | Teslim |
|---|---|
| 15:16 | Repo + branch + shared schema iskeleti |
| 16:46 | `/health`, koordinat kararı, bir çalışan geometry displacement |
| 18:30 | 6 tool masks/signatures ve API upload/job iskeleti |
| 20:30 | AI'dan gelen gerçek GLB ile API result entegrasyonu |
| 22:30 | Browser uçtan uca upload → job → GLB |
| 01:00 | before/after ve export dahil E2E |
| 05:00 | P0 freeze; hidden test simülasyonu |
| 08:00 | README, lisans, privacy ve demo akışı |
| 10:30 | release candidate / clean run |
| 12:00 | yalnız blocker, tag hazırlığı |
| 12:30 | code freeze, `v0.1-hidden-test` tag |

Her 30–60 dakikada `integration` branch'e küçük PR. Bir modül yetişmiyorsa çalışan modülü kilitle; yeni framework/mimari ekleyerek diğerlerini bloke etme.

## 10. Senden beklenmeyen işler

- FaceVerse/DECA modelini sıfırdan eğitmek.
- AI checkpoint derin debugging'i tek başına üstlenmek.
- Frontend layout'u baştan yazmak.
- Yeni authentication, database, deployment/cloud sistemi eklemek.
- KVKK için hukuki görüş vermek.

Senin temel işin: **sözleşme + deformation + entegrasyon + gerçek hidden test başarısı**.
