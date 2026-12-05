"""Build the generic head TEMPLATE for mock mode from the ICT-FaceKit "Light" neutral mesh.

    python3 apps/web/scripts/head-template/build_head_template.py <generic_neutral_mesh.obj>

Source: https://github.com/USC-ICT/ICT-FaceKit (MIT), FaceXModel/generic_neutral_mesh.obj.
Writes apps/web/public/models/head_template.glb + head_template.meta.json.
Needs only numpy (no Blender; see assets/head-template/SOURCE.md).

Steps
 1. Keep the head + neck surface (M_Face, M_BackHead: all quads) and the eyeballs (sclera, iris).
    Teeth, tongue, lashes, lacrimal/occlusion layers are dropped. The open neck ring is capped.
 2. Exact X symmetry: mirror pairs by position, positions averaged so x(m) = -x(i) bit for bit.
 3. cm -> m (mm_to_world = 0.001), RH_Y_UP_Z_FORWARD, Frankfurt plane (tragion-orbitale) level,
    origin at the tragion midpoint.
 4. Smooth area-weighted normals (no UV split, so no seams), vertex colours: uniform skin with a
    light cavity shade, white sclera, grey-blue iris. No texture.
 5. Landmarks found from the geometry (profile curve + eye and ear shape), and the five deform.ts
    nose masks with smooth falloff. These are a FIRST, TEMPORARY version prepared in the frontend;
    anatomy and masks are Person 3's area and should be reviewed there.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "public" / "models"
MM_TO_WORLD = 0.001
CM = 0.01  # source units are centimetres

KEEP_SURFACE = ("M_Face", "M_BackHead")
KEEP_EYES = (("M_ScleraLeft", "M_ScleraRight", "sclera"), ("M_IrisLeft", "M_IrisRight", "iris"))

SKIN = np.array([0.80, 0.62, 0.53])
SCLERA = np.array([0.93, 0.91, 0.88])
IRIS = np.array([0.30, 0.38, 0.44])


# ---------------------------------------------------------------- OBJ
def read_obj(path: Path):
    verts: list[list[float]] = []
    groups: "OrderedDict[str, list[list[int]]]" = OrderedDict()
    cur = None
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("usemtl "):
            cur = line.split()[1]
            groups.setdefault(cur, [])
        elif line.startswith("f "):
            groups[cur].append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return np.array(verts, dtype=np.float64), groups


def mirror_map(P: np.ndarray, tol: float) -> np.ndarray:
    """Index of the vertex at (-x, y, z) for every vertex (brute force in chunks; no scipy)."""
    m = P * np.array([-1.0, 1.0, 1.0])
    out = np.empty(len(P), dtype=np.int64)
    for a in range(0, len(P), 512):
        d = ((m[a : a + 512, None, :] - P[None, :, :]) ** 2).sum(-1)
        out[a : a + 512] = d.argmin(1)
        if np.sqrt(d.min(1)).max() > tol:
            raise SystemExit(f"no mirror vertex within {tol} for a vertex near {a}")
    if not np.array_equal(out[out], np.arange(len(P))):
        raise SystemExit("mirror map is not one-to-one")
    return out


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def falloff(d, inner, outer):
    """1 inside `inner`, smooth to 0 at `outer` (same shape as geometry/nose_regions smooth_falloff)."""
    return 1.0 - smoothstep(inner, outer, d)


# ---------------------------------------------------------------- build
def build(obj_path: Path):
    V, groups = read_obj(obj_path)

    # 1. surface + eyes, re-indexed compactly
    quads = [f for g in KEEP_SURFACE for f in groups[g]]
    assert all(len(f) == 4 for f in quads), "head surface is expected to be all quads"
    polys: list[list[int]] = list(quads)
    part: dict[int, str] = {}
    for f in quads:
        for i in f:
            part[i] = "skin"
    for left, right, name in KEEP_EYES:
        for g in (left, right):
            for f in groups[g]:
                polys.append(f)
                for i in f:
                    part[i] = name
    used = sorted(part)
    remap = {old: new for new, old in enumerate(used)}
    P = V[used] * CM
    kind = np.array([part[i] for i in used])
    polys = [[remap[i] for i in f] for f in polys]
    n_surface_faces = len(quads)

    # cap the neck: one boundary loop on the skin surface, closed with a centre fan
    edge_use = Counter()
    for f in polys[:n_surface_faces]:
        for k in range(4):
            a, b = f[k], f[(k + 1) % 4]
            edge_use[(min(a, b), max(a, b))] += 1
    directed = {}
    for f in polys[:n_surface_faces]:
        for k in range(4):
            a, b = f[k], f[(k + 1) % 4]
            if edge_use[(min(a, b), max(a, b))] == 1:
                directed[a] = b
    if not directed:
        raise SystemExit("expected an open neck ring")
    start = next(iter(directed))
    ring = [start]
    while directed[ring[-1]] != start:
        ring.append(directed[ring[-1]])
    if len(ring) != len(directed):
        raise SystemExit(f"expected ONE boundary loop, found pieces ({len(ring)} of {len(directed)} edges)")
    centre = P[ring].mean(0)
    centre[0] = 0.0
    P = np.vstack([P, centre])
    kind = np.append(kind, "skin")
    c = len(P) - 1
    # boundary edges run a->b inside their quad; the cap triangle uses b->a so it faces outward
    cap = [[directed[a], a, c] for a in ring]
    n_quads = sum(1 for f in polys if len(f) == 4)
    n_tris = sum(1 for f in polys if len(f) == 3) + len(cap)

    # 2. exact symmetry
    mirror = mirror_map(P, tol=0.002 * CM * 100)  # 0.2 mm
    selfm = mirror == np.arange(len(P))
    Q = P.copy()
    Q[:, 0] = 0.5 * (P[:, 0] - P[mirror, 0])
    Q[:, 1:] = 0.5 * (P[:, 1:] + P[mirror, 1:])
    Q[selfm, 0] = 0.0
    P = Q

    # 3. landmarks (pre-alignment frame), Frankfurt alignment, origin at tragion midpoint
    lm = find_landmarks(P, kind, mirror)
    orb_l = lm.pop("_orbitale_L")
    orb_r = mirror[orb_l]
    tr = 0.5 * (P[lm["tragion_L"]] + P[lm["tragion_R"]])
    orb = 0.5 * (P[orb_l] + P[orb_r])
    d = orb - tr
    pitch = np.arctan2(d[1], d[2])  # rotate about X so orbitale has the tragion's height
    ca, sa = np.cos(-pitch), np.sin(-pitch)
    R = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    P = (P - tr) @ R.T
    P[selfm, 0] = 0.0
    # re-symmetrise after the rotation (rotation about X keeps x, but float noise on y/z pairs)
    P[:, 1:] = 0.5 * (P[:, 1:] + P[mirror, 1:])
    P[:, 0] = 0.5 * (P[:, 0] - P[mirror, 0])

    # 4. triangles (quads split on a fixed diagonal) + normals + colours
    tris = []
    for f in polys:
        if len(f) == 4:
            tris += [[f[0], f[1], f[2]], [f[0], f[2], f[3]]]
        else:
            tris.append(f)
    tris += cap
    T = np.array(tris, dtype=np.int64)
    N = vertex_normals(P, T)
    colours = np.tile(SKIN, (len(P), 1))
    colours[kind == "sclera"] = SCLERA
    colours[kind == "iris"] = IRIS
    shade = cavity(P, T, N)
    skin = kind == "skin"
    colours[skin] *= shade[skin, None]

    quad_edges = sorted({(min(a, b), max(a, b)) for f in polys for a, b in zip(f, f[1:] + f[:1])})

    # 5. masks
    P32 = P.astype(np.float32)
    regions = nose_masks(P32.astype(np.float64), lm, mirror, kind)

    landmarks = {k: {"index": int(i), "position": [float(x) for x in P32[i]]} for k, i in lm.items()}
    return P32, N.astype(np.float32), colours.astype(np.float32), T, quad_edges, mirror, landmarks, regions, {
        "vertices": len(P),
        "quads": n_quads,
        "triangles": n_tris,
        "triangle_ratio": n_tris / (n_quads + n_tris),
        "neck_ring": len(ring),
        "frankfurt_pitch_deg": float(np.degrees(pitch)),
    }


def vertex_normals(P, T):
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def cavity(P, T, N):
    """Light cavity shade (0.78..1): how far a vertex sits behind its neighbours along its normal."""
    nb_sum = np.zeros_like(P)
    nb_cnt = np.zeros(len(P))
    for a, b in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
        np.add.at(nb_sum, T[:, a], P[T[:, b]])
        np.add.at(nb_cnt, T[:, a], 1)
    mean = nb_sum / np.maximum(nb_cnt, 1)[:, None]
    depth = ((mean - P) * N).sum(1)  # > 0 in concave spots
    scale = np.percentile(np.abs(depth), 98) + 1e-12
    return 1.0 - 0.22 * np.clip(depth / scale, 0, 1)


# ---------------------------------------------------------------- landmarks
def find_landmarks(P, kind, mirror):
    skin = kind == "skin"
    centre = (mirror == np.arange(len(P))) & skin
    # front profile: centerline vertices on the face (z above the head's mid depth)
    zc = 0.5 * (P[skin, 2].min() + P[skin, 2].max())
    cand = np.where(centre & (P[:, 2] > zc))[0]
    # Outer surface only: drop a centerline vertex when skin within 3 mm of the midline lies more
    # than 2 mm in front of it at the same height (inner mouth/nostril surfaces are also on x = 0).
    near_mid = np.where(skin & (np.abs(P[:, 0]) < 0.003))[0]
    keep = []
    for i in cand:
        same = near_mid[np.abs(P[near_mid, 1] - P[i, 1]) < 0.0015]
        if not np.any(P[same, 2] > P[i, 2] + 0.002):
            keep.append(i)
    prof = np.array(sorted(keep, key=lambda i: -P[i, 1]))  # top -> bottom
    y, z = P[prof, 1], P[prof, 2]

    eye = (kind == "sclera") | (kind == "iris")
    eye_y = P[eye, 1].mean()
    i_prn = int(np.argmax(np.where((y < eye_y), z, -np.inf)))  # nose tip: most anterior below the eyes
    above = np.where(y > P[prof[i_prn], 1])[0]
    i_nas = int(above[np.argmin(np.where(y[above] < eye_y + 0.03, z[above], np.inf))])  # deepest point near eye level
    below = np.where(y < y[i_prn])[0]

    def local(sel, fn):
        return int(sel[fn(z[sel])])

    # walking down from the tip: subnasale (min z), labrale superius (max), stomion (min), labrale inferius (max), sulcus (min), pogonion (max)
    def next_extreme(start_y, want_max, span=0.03):
        sel = np.where((y < start_y) & (y > start_y - span))[0]
        return local(sel, np.argmax if want_max else np.argmin)

    i_sn = next_extreme(y[i_prn], False, 0.025)
    i_ls = next_extreme(y[i_sn], True, 0.02)
    i_sto = next_extreme(y[i_ls], False, 0.015)
    i_li = next_extreme(y[i_sto], True, 0.02)
    i_sul = next_extreme(y[i_li], False, 0.02)
    i_pog = next_extreme(y[i_sul], True, 0.03)

    def on_profile_at(yv):
        return int(prof[np.argmin(np.abs(y - yv))])

    nas, prn, sn = prof[i_nas], prof[i_prn], prof[i_sn]
    L = y[i_nas] - y[i_prn]
    lm = {
        "nasion": int(nas),
        "rhinion": on_profile_at(y[i_nas] - 0.45 * L),
        "supratip": on_profile_at(y[i_prn] + 0.12 * L),
        "pronasale": int(prn),
        "columella": on_profile_at(0.5 * (y[i_prn] + y[i_sn])),
        "subnasale": int(sn),
        "stomion": int(prof[i_sto]),
        "pogonion": int(prof[i_pog]),
    }

    left = skin & (P[:, 0] > 0)

    def nearest(mask, point):
        idx = np.where(mask)[0]
        return int(idx[np.argmin(((P[idx] - point) ** 2).sum(1))])

    # tip-defining point: most anterior skin point ~4.5 mm left of the tip at tip height
    tdp = nearest(left & (np.abs(P[:, 1] - P[prn, 1]) < 0.003), P[prn] + [0.0045, 0, 0.01])
    lm["tip_defining_point_L"] = tdp
    # alar base: most lateral nose point just above subnasale, ahead of the cheek plane
    ys = P[sn, 1]
    # Ala = skin standing out in front of the cheek: compare each point's depth with the cheek
    # surface 6 mm further out at the same height (the cheek has no such step).
    def ala_edge(y0, y1):
        band = left & (P[:, 1] > ys + y0) & (P[:, 1] < ys + y1) & (P[:, 0] < 0.024) & (P[:, 2] > P[sn, 2] - 0.015)
        idx = np.where(band)[0]
        idx = idx[P[idx, 2] > P[sn, 2] - 0.010]
        return int(idx[np.argmax(P[idx, 0])])

    lm["alar_base_L"] = ala_edge(0.0, 0.004)
    lm["alar_crease_L"] = ala_edge(0.004, 0.010)

    # canthi: skin vertices on the lid margin (closest to the left sclera), innermost / outermost
    sc = (kind == "sclera") & (P[:, 0] > 0)
    sc_c = P[sc].mean(0)
    sc_r = np.linalg.norm(P[sc] - sc_c, axis=1).mean()
    near = left & (np.abs(np.linalg.norm(P - sc_c, axis=1) - sc_r) < 0.0015) & (P[:, 2] > sc_c[2]) & (np.abs(P[:, 1] - sc_c[1]) < 0.006)
    idx = np.where(near)[0]
    lm["endocanthion_L"] = int(idx[np.argmin(P[idx, 0])])
    lm["exocanthion_L"] = int(idx[np.argmax(P[idx, 0])])
    # orbitale (for the Frankfurt plane): skin ~10 mm below the eye centre, most anterior there
    ob = left & (np.abs(P[:, 0] - sc_c[0]) < 0.004) & (np.abs(P[:, 1] - (sc_c[1] - 0.012)) < 0.003)
    lm["_orbitale_L"] = int(np.where(ob)[0][np.argmax(P[ob, 2])])

    # tragion: on the left ear, the most anterior skin point of the ear root at ear-canal height.
    # Ear = skin points far out to the side, behind the eye, between ~6 cm below and 2 cm above
    # eye level (the neck flares wider further down, so a plain "max |x|" finds the shoulders).
    band = left & (P[:, 2] < sc_c[2] - 0.05) & (P[:, 1] > sc_c[1] - 0.06) & (P[:, 1] < sc_c[1] + 0.02)
    ear = band & (P[:, 0] > np.percentile(P[band, 0], 75))
    ear_y = P[ear, 1]
    canal_y = ear_y.min() + 0.45 * (ear_y.max() - ear_y.min())
    cand = ear & (np.abs(P[:, 1] - canal_y) < 0.004)
    lm["tragion_L"] = int(np.where(cand)[0][np.argmax(P[cand, 2])])

    for k in [k for k in lm if k.endswith("_L") and not k.startswith("_")]:
        lm[k[:-2] + "_R"] = int(mirror[lm[k]])
    return lm


# ---------------------------------------------------------------- masks
def nose_masks(P, lm, mirror, kind):
    """Five deform.ts masks (mm-based falloffs) honouring RegionMasks' constraints."""
    mm = 1.0 / MM_TO_WORLD
    skin = kind == "skin"
    X, Y, Z = P[:, 0] * mm, P[:, 1] * mm, P[:, 2] * mm
    pt = {k: P[i] * mm for k, i in lm.items()}
    front = skin & (Z > pt["subnasale"][2] - 14)  # nose surface and its immediate surroundings

    def dist(p):
        return np.sqrt((X - p[0]) ** 2 + (Y - p[1]) ** 2 + (Z - p[2]) ** 2)

    nas, rh, prn, sn = pt["nasion"], pt["rhinion"], pt["pronasale"], pt["subnasale"]
    dorsum_len = nas[1] - prn[1]

    # alar (each side): around the alar base, its own side only
    al = falloff(dist(pt["alar_base_L"]), 2.5, 7.5) * (X > 0) * front
    ar = falloff(dist(pt["alar_base_R"]), 2.5, 7.5) * (X < 0) * front

    # tip: lobule + columella as one unit (tip rotation turns both about subnasale). A tube around
    # the subnasale -> pronasale segment; weight ramps from 0 at the pivot to 1 along the columella.
    axis = prn - sn
    length = float(np.linalg.norm(axis))
    u = axis / length
    t = ((X - sn[0]) * u[0] + (Y - sn[1]) * u[1] + (Z - sn[2]) * u[2]) / length
    tc = np.clip(t, 0.0, 1.0)
    dseg = np.sqrt((X - sn[0] - tc * axis[0]) ** 2 + (Y - sn[1] - tc * axis[1]) ** 2 + (Z - sn[2] - tc * axis[2]) ** 2)
    tip = falloff(dseg, 4.0, 10.0) * smoothstep(0.05, 0.4, t) * front
    tip[(al + ar) > 0] = 0.0

    # dorsal hump: a band along the dorsum centred on rhinion, nasion and tip outside it
    reach = 0.9 * min(nas[1] - rh[1], rh[1] - prn[1])
    hump = falloff(np.abs(Y - rh[1]), 0.35 * reach, reach) * falloff(np.abs(X), 3.0, 8.0) * front
    hump *= (Z > rh[2] - 8)

    # bridge (dorsal width): lateral nasal walls between nasion and supratip, disjoint from the tip
    mid = 0.5 * (nas[1] + pt["supratip"][1])
    half = 0.5 * (nas[1] - pt["supratip"][1])
    bridge = falloff(np.abs(Y - mid), 0.5 * half, half) * falloff(np.abs(X), 6.0, 11.0) * front
    bridge *= (Z > rh[2] - 12)
    bridge[tip > 0] = 0.0

    masks = {"dorsal_hump": hump, "tip": tip, "alar_left": al, "alar_right": ar, "bridge": bridge}
    # exact mirror weights (alar sides swap)
    for k in ("dorsal_hump", "tip", "bridge"):
        w = masks[k]
        masks[k] = np.where(P[:, 0] >= 0, w, w[mirror])
    masks["alar_right"] = masks["alar_left"][mirror]
    out = {}
    for k, w in masks.items():
        w = np.clip(w, 0, 1)
        idx = np.nonzero(w > 1e-6)[0]
        out[k] = {"index": [int(i) for i in idx], "weight": [round(float(x), 6) for x in w[idx]]}
    if dorsum_len <= 0:
        raise SystemExit("profile search failed: nasion below the tip")
    return out


# ---------------------------------------------------------------- GLB
def write_glb(path: Path, P, N, C, T):
    bins, views, accessors = bytearray(), [], []

    def add(arr: np.ndarray, target, comp, typ, minmax=False):
        while len(bins) % 4:
            bins.append(0)
        off = len(bins)
        data = arr.tobytes()
        bins.extend(data)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": int(arr.shape[0]), "type": typ}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(0)]
            acc["max"] = [float(x) for x in arr.max(0)]
        accessors.append(acc)
        return len(accessors) - 1

    ip = add(P, 34962, 5126, "VEC3", True)
    inn = add(N, 34962, 5126, "VEC3")
    ic = add(C, 34962, 5126, "VEC3")
    ii = add(T.astype(np.uint32).reshape(-1), 34963, 5125, "SCALAR")
    gltf = {
        "asset": {"version": "2.0", "generator": "PRO SICHT build_head_template.py (from ICT-FaceKit, MIT)"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "head_template"}],
        "meshes": [{"name": "head_template", "primitives": [{"attributes": {"POSITION": ip, "NORMAL": inn, "COLOR_0": ic}, "indices": ii, "material": 0}]}],
        "materials": [{"name": "skin_template", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 0.6}}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(bins)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    while len(bins) % 4:
        bins.append(0)
    total = 12 + 8 + len(js) + 8 + len(bins)
    with path.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(bins), 0x004E4942) + bytes(bins))


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    src = Path(sys.argv[1])
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    P, N, C, T, quad_edges, mirror, landmarks, regions, stats = build(src)
    OUT.mkdir(parents=True, exist_ok=True)
    glb = OUT / "head_template.glb"
    write_glb(glb, P, N, C, T)
    meta = {
        "units": "m",
        "mm_to_world": MM_TO_WORLD,
        "axis": "RH_Y_UP_Z_FORWARD",
        "vertex_count": int(len(P)),
        "quad_edges": [int(i) for e in quad_edges for i in e],
        "symmetry_map": [int(i) for i in mirror],
        "landmarks": landmarks,
        "regions": regions,
        "source": {"name": "ICT-FaceKit Light, generic_neutral_mesh.obj", "license": "MIT", "version": f"sha256:{sha}"},
        "notes": "Generic template, not a person. Landmarks and nose masks are a temporary frontend version; review with Person 3.",
    }
    (OUT / "head_template.meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    stats["glb_bytes"] = glb.stat().st_size
    stats["meta_bytes"] = (OUT / "head_template.meta.json").stat().st_size
    stats["mask_vertices"] = {k: len(v["index"]) for k, v in regions.items()}
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
