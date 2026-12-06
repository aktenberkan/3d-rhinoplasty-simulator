"""Experimental hair texture on the existing FLAME head; no added geometry."""
from types import SimpleNamespace

import numpy as np


def extend_observed_hair(texture, observed, scalp):
    """Extend actual hair texels into unseen scalp. Generated texels remain marked as such."""
    from scipy.ndimage import distance_transform_edt

    out = texture.copy()
    if not observed.any():
        return out
    _, indices = distance_transform_edt(~observed, return_indices=True)
    missing = scalp & ~observed
    out[missing] = texture[indices[0][missing], indices[1][missing]]
    return out


def composite_scalp(topo, base, views, images, probabilities, skin_texture, generated, hair_rgb):
    import cv2

    from ai.hair_shell import HairShell, _soft, hair_alpha, shell_region
    from ai.texture_projection import _interp, _pad_islands, bake_texture, uv_texel_map

    if probabilities is None or hair_rgb is None:
        return skin_texture, generated, {'mode': 'scalp_texture', 'status': 'no_detected_hair'}
    region = shell_region(topo)
    selected = np.flatnonzero(region[topo.faces].all(1))
    src = np.unique(topo.faces[selected])
    remap = np.full(len(base), -1, np.int64)
    remap[src] = np.arange(len(src))
    # Sampling helper only: exactly the original vertices; never fit/export a shell.
    patch = HairShell(base[src], remap[topo.faces[selected]], src, selected, {})
    alpha_vertices = np.zeros(len(base))
    alpha_vertices[src] = hair_alpha(patch, [v.camera for v in views], probabilities, True)
    # Unseen/misprojected skull must not expose skin through a hair texture. Keep the
    # forehead/temple hairline controlled by the real photos, and preserve eyes/ears.
    core = region & ~np.isin(np.arange(len(base)), np.r_[topo.masks['face'], topo.masks['forehead']])
    alpha_vertices[core] = 1
    resolution = min(1536, skin_texture.shape[0])
    tri_id, bary = uv_texel_map(topo.uv, topo.tri_uv, resolution)
    fits = [SimpleNamespace(name=v.name, image_rgb=images[v.name], lms2d=None,
                            vs_proj=v.proj, normals_cam=v.normals_cam) for v in views]
    hair, gen, _ = bake_texture(fits, topo.faces, tri_id, bary,
                               np.tile(hair_rgb, (len(base), 1)), region,
                               extra_photo_masks=[_soft(p[..., 1]) for p in probabilities], feather_px=3)
    occ = tri_id >= 0
    t, w = tri_id[occ], bary[occ]
    allowed = np.zeros_like(occ)
    allowed[occ] = _interp(region.astype(float)[:, None], topo.faces, t, w)[:, 0] > 0.5
    observed = occ & allowed & ~gen
    hair = extend_observed_hair(hair, observed, allowed)
    alpha = np.zeros(tri_id.shape, np.float32)
    alpha[occ] = _interp(alpha_vertices[:, None], topo.faces, t, w)[:, 0]
    alpha *= allowed
    # A small UV feather avoids a hard cut at the geometric scalp support boundary.
    alpha *= np.clip(cv2.distanceTransform((allowed | ~occ).astype(np.uint8), cv2.DIST_L2, 5) / 3, 0, 1)
    # UV island edges are seams, not hairlines: extend colour/alpha outside the
    # island so interpolation cannot reveal a pale stripe on the back of the head.
    _pad_islands(hair, occ, 8)
    for _ in range(8):
        padded = cv2.dilate(alpha, np.ones((3, 3), np.uint8))
        alpha[~occ] = padded[~occ]
    size = skin_texture.shape[0]
    alpha = cv2.resize(alpha, (size, size), interpolation=cv2.INTER_LINEAR)
    hair = cv2.resize(hair, (size, size), interpolation=cv2.INTER_CUBIC)
    seen = cv2.resize(observed.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
    combined = np.rint(skin_texture * (1 - alpha[..., None]) + hair * alpha[..., None]).astype(np.uint8)
    provenance = generated.copy()
    changed = alpha > 0.01
    provenance[changed & ~seen] = True
    provenance[(alpha > 0.99) & seen] = False
    return combined, provenance, {'mode': 'scalp_texture', 'status': 'applied',
                                  'photo_hair_texels': int(observed.sum()),
                                  'filled_hair_texels': int((allowed & ~observed).sum()),
                                  'texture_resolution': resolution, 'added_vertices': 0,
                                  'unseen_fill': 'nearest observed hair texels; generated, not measured'}
