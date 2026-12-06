"""Train/evaluate the three-view nose-depth prior (ai/nose_prior.py) on London subjects.

Stage ``extract``: per subject, load the three-view FLAME fit (GLB from an API job), segment both
real profile photos, register the fit to each (yaw <= 8 deg, frozen) and fit the 5 depth-basis
coefficients that best explain the photo nose edge (teacher; bounded +-6 mm, light ridge).
Stage ``cv``: subject-disjoint K-fold. For each held-out subject the prior is trained only on the
other folds' teachers, applied to the held-out fit WITHOUT its photos, and scored on both of its
profile photos (nose-band RMS, % face height, registration frozen on the baseline).
Stage ``fit``: train on all subjects and write ai/nose_prior.json (numbers only, no faces).
Outputs (private: derived from real photos) go to outputs/nose-prior/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
OUT = Path("outputs/nose-prior")
PHOTOS = Path("/mnt/c/Users/Timucin/Downloads/Yakin_Kadraj_Yuz_Fotograflari_London")
VIEWS = (("left_profile", True), ("right_profile", False))


def extract(sids):
    from scipy.optimize import lsq_linear

    from ai.faceverse_adapter import load_rgb
    from ai.flame_assets import topology
    from ai.landmarks import Landmarker
    from ai.nose_prior import _basis, features
    from ai.profile_fit import NASION, SUBNASALE, align, image_profile, rot
    from ai.profile_refinement import landmark_indices
    from ai.segmentation import SelfieMulticlassSegmenter
    from geometry.export import load_editable_glb

    topo, seg, lmk = topology(), SelfieMulticlassSegmenter(), Landmarker()
    kp = landmark_indices(topo)
    jobs = json.loads((OUT / "jobs.json").read_text())
    cases = {c["subject_id"]: c for c in json.loads((PHOTOS / "cases.json").read_text())}
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    for sid in sids:
        dst = OUT / "data" / f"{sid}.npz"
        if dst.exists() or jobs.get(sid, {}).get("status") != "ready":
            continue
        _, mesh = load_editable_glb(Path("outputs/dev-api") / jobs[sid]["job"] / "original.glb")
        base = np.asarray(mesh.vertices, np.float64)[:5023] / 1000.0
        vs = base * [1, -1, -1]
        det = lmk.detect(load_rgb(str(PHOTOS / cases[sid]["inputs"]["front"])))
        if det is None or det[1] is None:
            continue
        f = np.asarray(det[1])
        s0 = np.linalg.norm(f[9, :2] - f[152, :2]) / np.linalg.norm(base[kp[9], :2] - base[kp[152], :2])
        rec = {"features": features(base, topo), "base": base}
        meta = {}
        for name, left in VIEWS:
            edge = image_profile(seg.probabilities(load_rgb(str(PHOTOS / cases[sid]["reference_views"][name]))), left)
            al = align(vs, edge, s0, kp, topo.faces, exclude_nose=False)
            if al is None:
                meta[name] = None
                continue
            yc, fy, nb = al["curve"]
            yy = np.rint(al["s"] * yc + al["ty"]).astype(int)
            target = edge[np.clip(yy, 0, len(edge) - 1)]
            valid = nb & (yy >= 0) & (yy < len(edge)) & np.isfinite(target)
            if valid.sum() < 12 or valid.sum() < nb.sum() * 0.9:
                meta[name] = None
                continue
            R = rot(al["pitch"], al["yaw_off"])
            lm = vs[kp[[NASION, SUBNASALE]]] @ R.T
            t = (yc - lm[0, 1]) / (lm[1, 1] - lm[0, 1])
            residual = (target - al["tx"]) / al["s"] - fy
            B = _basis(t[valid]) * R[2, 2]
            A = np.vstack([B, np.eye(5) * 0.3])
            b = np.r_[residual[valid], np.zeros(5)]
            coef = lsq_linear(A, b, bounds=(-0.006, 0.006)).x
            rec[f"teacher_{name}"] = coef
            rec[f"edge_{name}"] = edge
            meta[name] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in al.items() if k != "curve"}
        np.savez(dst, **rec)
        (OUT / "data" / f"{sid}.json").write_text(json.dumps(meta))
        print(sid, {k: (np.round(rec[k] * 1000, 2).tolist()) for k in rec if k.startswith("teacher")}, flush=True)


def load_all():
    rows = []
    for p in sorted((OUT / "data").glob("*.npz")):
        d = dict(np.load(p))
        meta = json.loads(p.with_suffix(".json").read_text())
        teach = [d[f"teacher_{n}"] for n, _ in VIEWS if f"teacher_{n}" in d]
        if not teach:
            continue
        rows.append({"sid": p.stem, "x": d["features"], "y": np.mean(teach, 0) * 1000, "base": d["base"], "meta": meta,
                     "edges": {n: d[f"edge_{n}"] for n, _ in VIEWS if f"edge_{n}" in d}})
    return rows


def train(rows, lam, strength, bound=4.0, name="cv"):
    X = np.array([r["x"] for r in rows])
    Y = np.array([r["y"] for r in rows])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    Yc = Y - Y.mean(0)
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ Yc) if np.isfinite(lam) else np.zeros((Z.shape[1], 5))
    return {"name": name, "feature_mean": mu.tolist(), "feature_std": sd.tolist(), "intercept_mm": Y.mean(0).tolist(),
            "weights_mm": W.tolist(), "strength": strength, "bound_mm": bound, "lambda": lam, "n_train": len(rows)}


def score(row, verts, topo):
    from ai.profile_refinement import score_fixed

    out = {}
    for n, _ in VIEWS:
        pl = row["meta"].get(n)
        if pl is None or n not in row["edges"]:
            continue
        pl = {**pl, "sample_y": np.asarray(pl["sample_y"]), "nose_mask": np.asarray(pl["nose_mask"])}
        out[n] = score_fixed(verts, topo, row["edges"][n], pl)["nose"]
    return out


def cv(k, configs):
    from ai.flame_assets import topology
    from ai.nose_prior import apply

    topo = topology()
    rows = load_all()
    rng = np.random.default_rng(20261206)
    fold = rng.permutation(len(rows)) % k
    print(f"{len(rows)} subjects with at least one usable profile; {k} folds", flush=True)
    base_scores = [score(r, r["base"], topo) for r in rows]
    results = {}
    for lam, strength in configs:
        deltas, per = [], []
        for i, r in enumerate(rows):
            model = train([rows[j] for j in range(len(rows)) if fold[j] != fold[i]], lam, strength)
            v, _ = apply(r["base"], topo, model)
            s = score(r, v, topo)
            for n in s:
                if s[n] is not None and base_scores[i].get(n) is not None:
                    deltas.append(s[n] - base_scores[i][n])
                    per.append((r["sid"], n, base_scores[i][n], s[n]))
        d = np.array(deltas)
        b = np.array([p[2] for p in per])
        boot = rng.choice(d, (5000, len(d))).mean(1)
        key = f"lam={lam},s={strength}"
        results[key] = {
            "views": len(d), "before_mean": round(float(b.mean()), 4), "after_mean": round(float((b + d).mean()), 4),
            "better": int((d < -0.01).sum()), "worse": int((d > 0.01).sum()), "max_regression": round(float(d.max()), 4),
            "delta_ci95": np.quantile(boot, [0.025, 0.975]).round(4).tolist()}
        print(key, results[key], flush=True)
    (OUT / "cv.json").write_text(json.dumps(results, indent=1))


CONTRACT_KEYS = ("dorsal_hump_mm", "tip_projection_mm", "tip_rotation_deg")
CONTRACT_BOUNDS = ((-4, 2), (-4, 4), (-15, 15))


def contract_masks(base_mm, topo):
    from ai.flame_assets import N_VERTS, fvd_like
    from ai.nose_masks import build_masks, nose_gate, snap_centerline
    from geometry.nose_regions import RegionMasks, mesh_identity

    fvd = fvd_like(topo)
    gate = nose_gate(fvd, base_mm)
    pos, cx, _, _ = snap_centerline(fvd, base_mm, gate)
    w, pairs, _ = build_masks(fvd, pos, N_VERTS, gate, cx)
    vh, th = mesh_identity(pos, topo.faces)
    return pos, RegionMasks(pos, topo.faces, w, pivot=pos[topo.landmarks["subnasale"]], centerline_x=cx,
                            vertex_order_hash=vh, topology_id=th, width_pairs=pairs)


def contract_apply(pos, topo, rm, p):
    from geometry.deform import apply_nose_modifications

    params = {**dict(dorsal_hump_mm=0.0, tip_projection_mm=0.0, tip_rotation_deg=0.0, tip_width_mm=0.0,
                     alar_width_mm=0.0, bridge_width_mm=0.0), **{k: float(v) for k, v in zip(CONTRACT_KEYS, p)}}
    return apply_nose_modifications(pos, topo.faces, rm, params, 1.0)


def extract_contract():
    """Teacher 2: best (hump, projection, rotation) of the CONTRACT deformation per profile photo."""
    from scipy.optimize import minimize

    from ai.flame_assets import topology

    topo = topology()
    for row in load_all():
        dst = OUT / "data" / f"{row['sid']}.contract.json"
        if dst.exists():
            continue
        pos, rm = contract_masks(row["base"] * 1000.0, topo)
        res = {}
        for n, _ in VIEWS:
            if row["meta"].get(n) is None or n not in row["edges"]:
                continue

            def f(p, n=n, pos=pos, rm=rm, row=row):
                p = np.clip(p, [b[0] for b in CONTRACT_BOUNDS], [b[1] for b in CONTRACT_BOUNDS])
                try:
                    v = contract_apply(pos, topo, rm, p) / 1000.0
                except Exception:
                    return 99.0
                sc = score({**row, "edges": {n: row["edges"][n]}}, v, topo).get(n)
                return 99.0 if sc is None else sc + 1e-4 * float(np.sum(np.square(p / [2, 2, 8])))

            best = minimize(f, [0.0, 0.0, 0.0], method="Nelder-Mead",
                            options={"xatol": 0.1, "fatol": 2e-3, "maxiter": 60,
                                     "initial_simplex": [[0, 0, 0], [1.0, 0, 0], [0, 1.5, 0], [0, 0, 6.0]]})
            res[n] = {"params": np.clip(best.x, [b[0] for b in CONTRACT_BOUNDS], [b[1] for b in CONTRACT_BOUNDS]).round(3).tolist(),
                      "score": round(float(best.fun), 4)}
        dst.write_text(json.dumps(res))
        print(row["sid"], res, flush=True)


def cv_contract(k=5):
    from ai.flame_assets import topology

    topo = topology()
    rows = [r for r in load_all() if (OUT / "data" / f"{r['sid']}.contract.json").exists()]
    teach = {r["sid"]: json.loads((OUT / "data" / f"{r['sid']}.contract.json").read_text()) for r in rows}
    rows = [r for r in rows if teach[r["sid"]]]
    rng = np.random.default_rng(20261206)
    fold = rng.permutation(len(rows)) % k
    print(f"{len(rows)} subjects; {k} folds", flush=True)
    prep = {r["sid"]: contract_masks(r["base"] * 1000.0, topo) for r in rows}
    base_scores = [score(r, prep[r["sid"]][0] / 1000.0, topo) for r in rows]
    for strength in (0.5, 0.75, 1.0):
        d, b = [], []
        for i, r in enumerate(rows):
            tr = [np.mean([v["params"] for v in teach[rows[j]["sid"]].values()], 0) for j in range(len(rows)) if fold[j] != fold[i]]
            p = np.median(tr, 0) * strength
            pos, rm = prep[r["sid"]]
            try:
                v = contract_apply(pos, topo, rm, p) / 1000.0
            except Exception:
                v = pos / 1000.0
            s = score(r, v, topo)
            for n in s:
                if s[n] is not None and base_scores[i].get(n) is not None:
                    d.append(s[n] - base_scores[i][n])
                    b.append(base_scores[i][n])
        d, b = np.array(d), np.array(b)
        boot = rng.choice(d, (5000, len(d))).mean(1)
        print(f"strength {strength}: prior(all data)={np.round(np.median([np.mean([v['params'] for v in teach[r['sid']].values()], 0) for r in rows], 0) * strength, 2).tolist()}",
              {"views": len(d), "before": round(float(b.mean()), 4), "after": round(float((b + d).mean()), 4),
               "better": int((d < -0.01).sum()), "worse": int((d > 0.01).sum()), "max_regression": round(float(d.max()), 4),
               "delta_ci95": np.quantile(boot, [0.025, 0.975]).round(4).tolist()}, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["extract", "cv", "fit", "extract-contract", "cv-contract"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--lam", type=float, default=30.0)
    ap.add_argument("--strength", type=float, default=0.7)
    a = ap.parse_args()
    if a.stage == "extract-contract":
        return extract_contract()
    if a.stage == "cv-contract":
        return cv_contract(a.k)
    if a.stage == "extract":
        extract(sorted(json.loads((OUT / "jobs.json").read_text())))
    elif a.stage == "cv":
        cv(a.k, [(lam, s) for lam in (float("inf"), 100.0, 30.0, 10.0) for s in (0.5, 0.7, 1.0)])
    else:
        rows = load_all()
        model = train(rows, a.lam, a.strength, name=f"london{len(rows)}_lam{a.lam:g}_s{a.strength:g}")
        Path("ai/nose_prior.json").write_text(json.dumps(model, indent=1))
        print("wrote ai/nose_prior.json", model["n_train"], "subjects", flush=True)


if __name__ == "__main__":
    main()
