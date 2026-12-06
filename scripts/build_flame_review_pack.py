"""Build Berkan's private offline HTML human review pack under /tmp/flame2023-private/nose-review/."""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path

from ai.flame2023.asset_loader import sha256_file
from scripts.inspect_london_face_set import private_output

NASAL_SHEETS = [
    ("nasion", "nasion.unverified.png"),
    ("pronasale", "pronasale.unverified.png"),
    ("subnasale", "subnasale.unverified.png"),
    ("alare_left", "alare_left.unverified.png"),
    ("alare_right", "alare_right.unverified.png"),
    ("columella", "columella.unverified.png"),
]


def _rel(from_dir: Path, target: Path) -> str | None:
    if not target.exists():
        return None
    return os.path.relpath(target, from_dir)


def _esc(value) -> str:
    return html.escape(str(value))


def build_review_pack(review_dir: str | Path = "/tmp/flame2023-private/nose-review", output: str | Path | None = None) -> Path:
    base = Path(review_dir)
    out_file = private_output(Path(output) if output is not None else base / "review_pack.html")
    out_dir = out_file.parent
    private_root = base.parent

    mapping_path = base / "mapping.unverified.v1.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(f"missing candidate mapping: {mapping_path}")
    mapping = json.loads(mapping_path.read_text())

    gaze_path = private_root / "gaze-review-v1" / "mapping.gaze.unverified.v1.json"
    gaze_doc = json.loads(gaze_path.read_text()) if gaze_path.is_file() else None

    regions_path = base / "compiled-v2" / "regions.unverified.v2.json"
    regions_doc = json.loads(regions_path.read_text()) if regions_path.is_file() else None

    tools_report_path = base / "tools-v2" / "report.json"
    tools_report = json.loads(tools_report_path.read_text()) if tools_report_path.is_file() else None

    preview_report_path = private_root / "preview-e2e-report" / "report.json"
    preview_report = json.loads(preview_report_path.read_text()) if preview_report_path.is_file() else None

    all_points = list(mapping.get("points", []))
    if gaze_doc:
        gaze_only = [p for p in gaze_doc.get("points", []) if p.get("region") == "gaze"]
        all_points.extend(gaze_only)

    point_rows_html = "\n".join(
        f"<tr>"
        f"<td><code>{_esc(p.get('name'))}</code></td>"
        f"<td><code>{_esc(p.get('region'))}</code></td>"
        f"<td>{_esc(p.get('detector_index'))}</td>"
        f"<td>{_esc(p.get('vertex_index'))}</td>"
        f"<td>{_esc(p.get('face_index'))}</td>"
        f"<td><code>{', '.join(f'{float(b):.4f}' for b in p.get('barycentric', []))}</code></td>"
        f"<td><code>{', '.join(f'{float(c):.5f}' for c in p.get('xyz', []))}</code></td>"
        f"<td><span class='badge warn'>{_esc(p.get('review_status', 'unverified'))}</span></td>"
        f"<td><code>{_esc(p.get('source', {}).get('method', ''))}</code></td>"
        f"</tr>"
        for p in all_points
    )

    nasal_cards = []
    for name, filename in NASAL_SHEETS:
        href = _rel(out_dir, base / filename)
        if href:
            nasal_cards.append(
                f"<div class='card'><a href='{_esc(href)}'><strong>{_esc(name)}</strong><br><img src='{_esc(href)}' alt='{_esc(name)}'></a></div>"
            )

    link_items = []
    candidates = [
        ("3D Yüzey Seçici (Surface Picker)", base / "surface_picker.html"),
        ("Altı Açı ROI Desteği (Geodesic Candidate)", base / "nose_roi_six_views.unverified.png"),
        ("Derlenmiş ROI ve 6 Araç Mühendislik QA (tools-v2)", base / "tools-v2" / "index.html"),
        ("Derlenmiş ROI 6 Açı Görseli", base / "tools-v2" / "regions_six_views.unverified.png"),
        ("Manuel 2D Nokta İşaretleme Paneli (v2)", base / "manual_2d_subject_037b30ed455e.v2.html"),
        ("Göz / İris Kutup Adayları ve Deri Düzeltme QA", private_root / "gaze-review-v1" / "index.html"),
        ("Göz / İris 3D Yüzey Seçici", private_root / "gaze-review-v1" / "surface_picker.html"),
        ("Göz / İris 6 Açı Görseli", private_root / "gaze-review-v1" / "gaze_six_views.unverified.png"),
        ("Göz Kaydı ve Doku Tanı Paketi (v2)", private_root / "eye-registration-review-v2" / "index.html"),
        ("Kişisel Fotoğraf Yerel E2E Tarayıcı Önizlemesi", private_root / "preview-e2e-report" / "index.html"),
        ("Texel-Center UV Tarayıcı İncelemesi (v2)", private_root / "browser-texel-centers-v2" / "index.html"),
        ("Gaze Fit Tarayıcı İncelemesi (v2)", private_root / "browser-gaze-fit-v2" / "index.html"),
    ]
    for label, path in candidates:
        href = _rel(out_dir, path)
        if href:
            link_items.append(f"<li><a href='{_esc(href)}'>{_esc(label)}</a> <code>{_esc(href)}</code></li>")

    preview_imgs_html = ""
    if preview_report:
        pdir = private_root / "preview-e2e-report"
        img_links = []
        for img_name in [
            "texture_front.png",
            "texture_right45.png",
            "texture_left45.png",
            "clay_rightProfile.png",
            "clay_bottom.png",
            "upload_ready.png",
        ]:
            href = _rel(out_dir, pdir / img_name)
            if href:
                img_links.append(
                    f"<div class='card'><a href='{_esc(href)}'><strong>{_esc(img_name)}</strong><br><img src='{_esc(href)}' alt='{_esc(img_name)}'></a></div>"
                )
        if img_links:
            preview_imgs_html = (
                "<h2>Gerçek Fotoğraf Yerel Önizleme Çıktısı (Deneysel • Onaysız)</h2>"
                f"<p>Kullanılan açılar: <code>{_esc(', '.join(preview_report.get('source_views', [])))}</code> | "
                f"Fotoğraf doku kapsamı: <code>{preview_report.get('texture_coverage', {}).get('photo_fraction', 0) * 100:.2f}%</code> | "
                f"Upload→Viewer: <code>{preview_report.get('upload_to_viewer_ms')} ms</code> | "
                f"<code>production_allowed={preview_report.get('production_allowed')}</code> | "
                f"<code>mm_to_world={preview_report.get('scale', {}).get('mm_to_world')}</code></p>"
                "<div class='grid'>" + "".join(img_links) + "</div>"
            )

    roi_summary = ""
    if regions_doc:
        pair_count = len(regions_doc.get("width_pairs", []))
        fixed_count = len(regions_doc.get("width_fixed_vertices", []))
        roi_summary = (
            f"<li>Compiled ROI Protocol: <code>{_esc(regions_doc.get('protocol_version'))}</code> | "
            f"status: <span class='badge warn'>{_esc(regions_doc.get('review_status'))}</span> | "
            f"<code>width_pairs={pair_count}</code>, <code>width_fixed_vertices={fixed_count}</code>, "
            f"<code>centerline_x={_esc(regions_doc.get('centerline_x'))}</code></li>"
        )
    if tools_report:
        roi_summary += (
            f"<li>Six-Tool Template QA: <code>{_esc(tools_report.get('scale_note', 'test-only scale'))}</code> | "
            f"supports: <code>{_esc(json.dumps(tools_report.get('support_counts', {})))}</code></li>"
        )

    html_doc = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>FLAME 2023 Open — Berkan İnsan İnceleme Paketi (UNVERIFIED)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 24px; color: #1b2b36; background: #f7fafc; }}
  h1, h2 {{ color: #0f2936; }}
  .banner {{ background: #fffbeb; border: 1px solid #f59e0b; color: #92400e; padding: 14px 16px; border-radius: 10px; margin-bottom: 20px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 12px; font-weight: 700; }}
  .badge.warn {{ background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 14px 0 24px; }}
  .card {{ background: #fff; border: 1px solid #dbe4ea; border-radius: 10px; padding: 10px; }}
  .card img {{ width: 100%; height: auto; border-radius: 6px; margin-top: 6px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; font-size: 12px; margin: 12px 0 24px; }}
  th, td {{ border: 1px solid #dbe4ea; padding: 6px 8px; text-align: left; }}
  th {{ background: #eef4f7; }}
  code {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 11px; }}
  ul {{ line-height: 1.7; }}
</style>
</head>
<body>
  <h1>FLAME 2023 Open — Berkan İnsan İnceleme Paketi</h1>
  <div class="banner">
    <strong>DURUM: UNVERIFIED / PRODUCTION BLOCKED</strong><br>
    Bu sayfa yalnızca yerel ve çevrimdışı insan denetimi içindir; otomatik onay vermez ve hiçbir görüntüyü dışarı yüklemez.
    Tüm üretim kapıları (<code>production_allowed=false</code>, <code>mm_to_world=null</code>) insan onayı verilene kadar kilitlidir.
  </div>

  <h2>1. Tek Sayfa Durum Özeti</h2>
  <ul>
    <li>FLAME Model SHA-256: <code>{_esc(mapping.get('model_sha256'))}</code></li>
    <li>Mapping Dosyası SHA-256: <code>{_esc(sha256_file(mapping_path))}</code> (<code>{_esc(mapping.get('protocol_version'))}</code>)</li>
    <li>Eşleme Durumu: <span class="badge warn">{_esc(mapping.get('review_status'))}</span> | <code>reviewer={_esc(mapping.get('reviewer'))}</code> | <code>production_allowed={_esc(mapping.get('production_allowed'))}</code></li>
    <li>Koordinat/Görünürlük Durumu: <code>coordinate_frame_reviewed={_esc(mapping.get('coordinate_frame_reviewed'))}</code>, <code>view_policy_reviewed={_esc(mapping.get('view_policy_reviewed'))}</code>, <code>visibility_by_role=unreviewed</code></li>
    <li>Fiziksel Ölçek: <code>mm_to_world=null</code> (kalibre edilmemiş)</li>
    {roi_summary}
  </ul>

  <h2>2. İnceleme Bağlantıları (Yerel Dosyalar)</h2>
  <ul>
    {''.join(link_items)}
  </ul>

  <h2>3. Altı Burun Landmark Aday Paftası</h2>
  <div class="grid">
    {''.join(nasal_cards)}
  </div>

  {preview_imgs_html}

  <h2>4. Aday Yüzey ve Göz Kutup Koordinatları</h2>
  <table>
    <thead>
      <tr>
        <th>İsim</th><th>Bölge</th><th>Detector ID</th><th>Vertex ID</th><th>Face ID</th><th>Barycentric</th><th>XYZ (model birimi)</th><th>Durum</th><th>Kaynak Yöntemi</th>
      </tr>
    </thead>
    <tbody>
      {point_rows_html}
    </tbody>
  </table>

  <h2>5. Berkan İçin Zorunlu İnsan Onayı Kontrol Listesi</h2>
  <ul>
    <li>[ ] Altı burun noktası (<code>nasion, pronasale, subnasale, alare_left, alare_right, columella</code>) ve yüz çerçeve noktaları yüzeyde anatomik olarak doğru mu?</li>
    <li>[ ] Çene/burun koordinat yönü ve yaw işareti (<code>flame_yaw_sign</code>, <code>detector_yaw_sign</code>) fotoğraflarla uyumlu mu?</li>
    <li>[ ] Görünüm bazlı görünürlük ağırlıkları (<code>visibility_by_role</code>) gizli noktaları dışlıyor mu?</li>
    <li>[ ] Derlenmiş burun ROI yan sınırları, sabit orta hat ankrajları (<code>width_fixed_vertices</code>) ve ayna çiftleri (<code>width_pairs</code>) anatomik olarak onaylı mı?</li>
    <li>[ ] Gerçek kişi dokusu, göz/kaş/dudak/burun hizalaması ve ölçek kalibrasyonu (<code>mm_to_world</code>) onaylandı mı?</li>
  </ul>
</body>
</html>
"""
    out_file.write_text(html_doc, encoding="utf-8")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", default="/tmp/flame2023-private/nose-review")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    path = build_review_pack(args.review_dir, args.output)
    print(json.dumps(dict(review_pack=str(path), review_status="unverified", production_allowed=False)))


if __name__ == "__main__":
    main()
