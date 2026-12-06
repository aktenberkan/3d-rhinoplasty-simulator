"""Subject-disjoint profile refinement evaluation on local London photo assets.

Only left profiles enter refinement. Right profiles are held out; registration is
frozen before edits. First 8 cached subjects are development, next 12 are test.
Run dev first, freeze settings, then test ONCE. Existing tracker weights stay frozen.
Outputs are local/private and include JSON records and before/after photo overlays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('outputs/detail-dev'))
    parser.add_argument('--photos', type=Path, default=Path('/mnt/c/Users/Timucin/Downloads/Yakin_Kadraj_Yuz_Fotograflari_London'))
    parser.add_argument('--out', type=Path, default=Path('outputs/profile-refinement-20'))
    parser.add_argument('--split', choices=['dev', 'test'], required=True)
    parser.add_argument('--strength', type=float, default=0.5)
    args = parser.parse_args()
    from PIL import Image, ImageDraw

    from ai.faceverse_adapter import load_rgb
    from ai.flame_assets import topology
    from ai.profile_fit import align, dense_points, image_profile, model_profile, rot
    from ai.profile_refinement import landmark_indices, refine_profile, score_fixed
    from ai.segmentation import SelfieMulticlassSegmenter

    files = sorted(args.cache.glob('track_*.pkl'))[:20]
    if len(files) != 20:
        raise ValueError('20 cached, distinct subjects required')
    subjects = [p.stem.split('_')[1] for p in files]
    assert len(set(subjects)) == 20
    source = Path('ai/profile_refinement.py').read_bytes() + Path('ai/profile_fit.py').read_bytes()
    protocol = {'dev': subjects[:8], 'test': subjects[8:], 'strength': args.strength,
                'fit_view': 'left_profile', 'held_out_view': 'right_profile',
                'code_sha256': hashlib.sha256(source).hexdigest(),
                'yaw_limit_degrees': 8, 'registration': 'baseline full contour, frozen after editing',
                'network_training': False}
    args.out.mkdir(parents=True, exist_ok=True)
    protocol_path = args.out / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Protocol/code changed: use a new output directory; do not overwrite a test')
    protocol_path.write_text(json.dumps(protocol, indent=2))
    result_path = args.out / f'{args.split}.json'
    if result_path.exists():
        raise ValueError('This split has already run; results are immutable')
    chosen = files[:8] if args.split == 'dev' else files[8:]
    topo = topology()
    kp = landmark_indices(topo)
    seg = SelfieMulticlassSegmenter()
    rows = []
    for p in chosen:
        sid = p.stem.split('_')[1]
        # Local trusted pipeline caches, never user-supplied pickle files.
        tracked = pickle.loads(p.read_bytes())
        if set(v.name for v in tracked.views) != {'front', 'right_45', 'left_45'}:
            raise ValueError(f'{sid}: cache includes a profile; held-out evaluation invalid')
        base = tracked.canonical
        front = next(v for v in tracked.views if v.name == 'front')
        xy, _ = front.camera.project(base)
        s0 = np.linalg.norm(xy[kp[9]] - xy[kp[152]]) / np.linalg.norm(base[kp[9], :2] - base[kp[152], :2])
        images, edges, placement = {}, {}, {}
        for name, left in [('left_profile', True), ('right_profile', False)]:
            images[name] = load_rgb(str(args.photos / 'photos' / f'london_{sid}' / f'{name}.jpeg'))
            edges[name] = image_profile(seg.probabilities(images[name]), left)
            placement[name] = align(base * [1, -1, -1], edges[name], s0, kp, topo.faces, exclude_nose=False)
        edited, report = refine_profile(base, topo, edges['left_profile'], s0, strength=args.strength)
        rec = {'subject': sid, 'refinement': report, 'metrics': {}}
        for name, left in [('left_profile', True), ('right_profile', False)]:
            al = placement[name]
            if al is None:
                rec['metrics'][name] = None
                continue
            rec['metrics'][name] = {'before': score_fixed(base, topo, edges[name], al),
                                    'after': score_fixed(edited, topo, edges[name], al),
                                    'yaw_at_limit': al['yaw_at_limit']}
            im = Image.fromarray(images[name])
            draw = ImageDraw.Draw(im)
            for mesh, colour in [(base, (230, 40, 40)), (edited, (0, 190, 210))]:
                vs = mesh * [1, -1, -1]
                yc, fy, _, _ = model_profile(vs, rot(al['pitch'], al['yaw_off']), kp, pts=dense_points(vs, topo.faces))
                coords = list(zip(((-1 if left else 1) * (al['s'] * fy + al['tx'])).tolist(),
                                  (al['s'] * yc + al['ty']).tolist()))
                draw.line(coords, fill=colour, width=4)
            draw.text((20, 20), f'{sid} {name}: red baseline, cyan refined', fill='black', stroke_width=1)
            im.thumbnail((540, 540))
            im.save(args.out / f'{sid}_{name}.jpg')
        np.save(args.out / f'canonical_{sid}.npy', edited)
        rows.append(rec)
        (args.out / f'{args.split}.partial.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(json.dumps(rec), flush=True)
    changes = [r['metrics']['right_profile'] for r in rows if r['metrics'].get('right_profile')]
    before = np.array([r['before']['nose'] for r in changes], float)
    after = np.array([r['after']['nose'] for r in changes], float)
    rng = np.random.default_rng(20261206)
    means = rng.choice(after - before, (10000, len(changes)), replace=True).mean(1)
    summary = {'subjects': len(rows), 'measured': len(changes),
               'applied': sum(r['refinement']['status'] == 'applied' for r in rows),
               'held_out_nose_mean_before': float(before.mean()), 'held_out_nose_mean_after': float(after.mean()),
               'improved': int((after < before - 0.01).sum()), 'worsened': int((after > before + 0.01).sum()),
               'delta_mean_bootstrap95': np.quantile(means, [0.025, 0.975]).tolist(),
               'max_regression_percentage_points': float((after - before).max())}
    result_path.write_text(json.dumps({'summary': summary, 'rows': rows}, indent=2, allow_nan=False))
    print('SUMMARY', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
