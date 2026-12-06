"""Assemble a private, read-only London acceptance report from completed experiments.

This never opens the source archive/cache or fits a model. It reports stored
held-out 2D observations, not independent 3D truth or personal likeness.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
import torch

from ai.flame2023.london_selection import compare_paired, file_sha, paired_metrics
from ai.flame2023.model import axis_angle_matrix
from scripts.inspect_london_face_set import private_output


def read(path):
    return json.loads(Path(path).read_text())


def mean(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def table(headers, rows):
    def cell(value):
        if isinstance(value, float):
            return f"{value:.6f}"
        return html.escape(str(value))

    return (
        "<table><tr>"
        + "".join(f"<th>{cell(v)}</th>" for v in headers)
        + "</tr>"
        + "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>" for row in rows)
        + "</table>"
    )


def page(body, title="Private London reconstruction review"):
    return (
        "<!doctype html><meta charset=\"utf-8\"><meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; connect-src 'none'\"><title>"
        + title
        + "</title><style>body{font:16px system-ui;background:#15191f;color:#e8ecf0;max-width:1500px;margin:36px auto;padding:0 24px;line-height:1.5}a{color:#8cceff}table{border-collapse:collapse;margin:18px 0;width:100%;font-size:14px}td,th{border:1px solid #445;padding:8px;text-align:left}img{max-width:100%;height:auto}h2{margin-top:40px}.notice{border:1px solid #c99c55;padding:18px;background:#2c261e}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}figure{margin:24px 0}figcaption{color:#b9c4d0}</style>"
        + body
    )


def assemble(root):
    root = private_output(root)
    selection = read(root / "selection.frozen.json")
    selected = selection["selected_candidate"]
    assert read(root / "locked_completion.json")["status"] == "completed_single_final_protocol"
    reports = {
        "development": [
            read(root / d / "report.json") for d in ("development_baselines", "development_priors")
        ],
        "validation": [read(root / "validation_candidates/report.json")],
        "locked_test": [read(root / "locked_geometry/report.json")],
    }
    geometry = {}
    coverage = {}
    observation_coverage = {}
    integrity = {}
    subject_rows = []
    pose_rows = []
    for split, group in reports.items():
        merged = {}
        for report in group:
            for s in report["subjects"]:
                dst = merged.setdefault(s["subject_id"], dict(roles=s["roles"], candidates={}))
                dst["candidates"].update(s["candidates"])
        names = list(next(iter(merged.values()))["candidates"])
        paired, excluded = paired_metrics(merged, names)
        geometry[split] = dict(
            candidates={n: compare_paired(paired, n, "baseline_13") for n in names},
            excluded=excluded,
            per_role={
                n: {
                    role: {
                        region: dict(
                            mean=mean(
                                [
                                    s["candidates"][n]["holdouts"][role]["scores"][region][0]
                                    for s in merged.values()
                                    if role in s["candidates"][n]["holdouts"]
                                ]
                            ),
                            measured_subjects=sum(
                                role in s["candidates"][n]["holdouts"]
                                and s["candidates"][n]["holdouts"][role]["scores"][region][0] is not None
                                for s in merged.values()
                            ),
                        )
                        for region in ("nose", "non_nasal", "eye", "cheek", "jaw", "ear_boundary")
                    }
                    for role in ("front", "right_45", "left_45", "right_profile", "left_profile")
                }
                for n in names
            },
        )
        coverage[split] = group[0]["detection_coverage"]
        observation_coverage[split] = {
            role: {
                mapping: {
                    "images": len(group[0]["subjects"]),
                    "visible_anchor_total": sum(
                        s["views"][role].get("visible_observations", {}).get(mapping, 0)
                        for s in group[0]["subjects"]
                    ),
                    "possible_anchor_total": len(group[0]["subjects"]) * int(mapping),
                    "population_observed_fraction": sum(
                        s["views"][role].get("visible_observations", {}).get(mapping, 0)
                        for s in group[0]["subjects"]
                    )
                    / (len(group[0]["subjects"]) * int(mapping)),
                }
                for mapping in ("13", "51")
            }
            for role in coverage[split]
        }
        integrity[split] = {}
        for name in names:
            checks = [
                entry["integrity"]
                for s in merged.values()
                for entry in [s["candidates"][name]["full_fit"], *s["candidates"][name]["holdouts"].values()]
            ]
            integrity[split][name] = dict(
                checked_meshes=len(checks),
                minimum_triangle_area=min(v["minimum_triangle_area"] for v in checks),
                defect_totals={
                    key: sum(v[key] for v in checks)
                    for key in (
                        "collapsed_faces",
                        "inverted_relative_to_reference",
                        "invalid_vertex_normals",
                        "nonmanifold_edges",
                        "inconsistent_internal_edge_winding",
                    )
                },
                exhaustive_self_intersection_test=False,
            )
        for row in paired:
            for name, m in row["metrics"].items():
                subject_rows.append(
                    dict(
                        split=split,
                        subject_id=row["subject_id"],
                        candidate=name,
                        common_roles=",".join(row["common_roles"]),
                        nose=m["nose"],
                        non_nasal=m["non_nasal"],
                        nasal_gain_vs_13=1 - m["nose"] / row["metrics"]["baseline_13"]["nose"],
                        face_gain_vs_13=1 - m["non_nasal"] / row["metrics"]["baseline_13"]["non_nasal"],
                        **{
                            region: mean(
                                [
                                    merged[row["subject_id"]]["candidates"][name]["holdouts"][role]["scores"][
                                        region
                                    ][0]
                                    for role in row["common_roles"]
                                ]
                            )
                            for region in ("eye", "cheek", "jaw", "ear_boundary")
                        },
                    )
                )
        for report, folder in zip(
            group,
            {
                "development": ["development_baselines", "development_priors"],
                "validation": ["validation_candidates"],
                "locked_test": ["locked_geometry"],
            }[split],
        ):
            for s in report["subjects"]:
                for name, case in s["candidates"].items():
                    p = np.load(root / folder / s["subject_id"] / f"{name}_full.npz")
                    rotation = axis_angle_matrix(torch.from_numpy(p["pose"][:, 0])).numpy()
                    yaw = np.degrees(np.arctan2(rotation[:, 0, 2], rotation[:, 2, 2]))
                    for i, role in enumerate(s["roles"]):
                        observed = case["full_fit"]["observed_yaw_deg"][i]
                        pose_rows.append(
                            dict(
                                split=split,
                                subject_id=s["subject_id"],
                                candidate=name,
                                role=role,
                                fitted_root_euler_yaw_deg=float(yaw[i]),
                                detector_yaw_deg=observed,
                                absolute_difference_deg=float(abs(yaw[i] - observed)),
                                local_pose_norm=float(np.linalg.norm(p["pose"][i, 1:])),
                                log_scale=float(p["log_scale"][i]),
                                translation=p["translation"][i].tolist(),
                            )
                        )
    texture = {}
    for split, folder in [
        ("development", "development_texture"),
        ("validation", "validation_texture"),
        ("locked_test", "locked_texture"),
    ]:
        report = read(root / folder / "report.json")
        texture[split] = dict(
            subjects=len(report["subjects"]),
            geometry_candidate=report["geometry_candidate"],
            modes={
                mode: dict(
                    photo_fraction=mean(
                        [s["modes"][mode]["coverage"]["photo_fraction"] for s in report["subjects"]]
                    ),
                    conflicts=mean(
                        [
                            s["modes"][mode]["coverage"]["multi_view_conflict_texels"]
                            for s in report["subjects"]
                        ]
                    ),
                    region_coverage={
                        region: mean(
                            [
                                s["modes"][mode]["coverage"]["region_coverage"][region]
                                for s in report["subjects"]
                            ]
                        )
                        for region in ["face", "ears", "scalp", "neck"]
                    },
                    bake_seconds=mean([s["modes"][mode]["bake_seconds"] for s in report["subjects"]]),
                )
                for mode in ["face_mask", "hybrid_mask"]
            },
            visual_acceptance=False,
            note="Visible patch boundaries, ear gaps and neutral posterior remain. Coverage is appearance only; no posterior photos.",
        )
    pose_summary = {
        split: {
            name: dict(
                mean_abs_detector_difference_deg=mean(
                    [
                        p["absolute_difference_deg"]
                        for p in pose_rows
                        if p["split"] == split and p["candidate"] == name
                    ]
                ),
                by_role={
                    role: mean(
                        [
                            p["absolute_difference_deg"]
                            for p in pose_rows
                            if p["split"] == split and p["candidate"] == name and p["role"] == role
                        ]
                    )
                    for role in coverage[split]
                },
            )
            for name in geometry[split]["candidates"]
        }
        for split in reports
    }
    personal_baseline_path = root.parent / "goal-acceptance/run-20261206-01/rigid_common_holdout/report.json"
    personal_baselines = read(personal_baseline_path) if personal_baseline_path.exists() else {}
    result = dict(
        status="research_improvement_verified_visual_acceptance_failed_pending_Berkan_review",
        selected_candidate=selected,
        branch="experiment/flame2023-open-pipeline",
        head="b1fd3c79e12dab1670f3f41bfc31dc947adab132",
        selection_sha256=file_sha(root / "selection.frozen.json"),
        provenance={
            split: {
                "runtime": group[0]["runtime"],
                "asset": group[0]["asset"],
                "manifest_sha256": group[0]["manifest_sha256"],
                "archive_sha256": group[0]["archive_sha256"],
                "mapping_sha256": group[0]["mapping_sha256"],
                "elapsed_seconds_per_report": [g["elapsed_seconds"] for g in group],
            }
            for split, group in reports.items()
        },
        geometry=geometry,
        detection_coverage=coverage,
        observation_coverage=observation_coverage,
        mesh_integrity=integrity,
        pose_consistency=dict(
            reference="detector-estimated yaw, not calibrated true pose; root rotation converted with atan2(R02,R22)",
            aggregate=pose_summary,
            per_view=pose_rows,
        ),
        texture=texture,
        per_subject=subject_rows,
        reproducibility=read(root / "reproducibility_checks.json"),
        locked_receipt=read(root / "locked_once.receipt.json"),
        locked_completion=read(root / "locked_completion.json"),
        real_photo_e2e=read(root / "personal_e2e_diagnostic/report.json"),
        manual_profile_experiments={
            name: read(root / name / "report.json")["aggregate"]
            for name in ("manual_multiview", "manual_selected")
        },
        personal_evaluations={
            name: read(root / name / "report.json") for name in ("personal_three", "personal_five_upload")
        },
        personal_same_policy_baselines={
            name: case for name, case in personal_baselines.items() if case["holdouts"]
        },
        safety=dict(
            production_allowed=False,
            editable_mesh=False,
            mm_to_world=None,
            nose_tools_enabled=False,
            ground_truth_3d=False,
            personal_likeness_proven=False,
            human_review_complete=False,
            commit_or_push=False,
        ),
        limitations=[
            "London scores compare source 2D landmarks under neutral rigid held-out alignment; no independent scan or metric scale.",
            "Most profiles have no accepted automatic observations. Null role metrics are unmeasured, not zero error.",
            "Core-only identities use two training views in leave-one-out folds; this is weak evidence of depth/profile fidelity.",
            "Automatic observation errors are correlated with the detector and unverified surface mapping.",
            "Manual subset annotations are agent-made visible source anchors, unverified by a human; three development subjects do not establish population accuracy.",
            "Identity-weighted primary means pool view-local IOD and profile crop normalizers; per-role and manual-normalizer strata must also be consulted.",
            "Texture boundaries and ear uncertainty fail visual acceptance; no local nasal residual passed the evidence gate.",
            "London performance does not establish Berkan likeness. Existing personal photos are assessed separately.",
        ],
    )
    (root / "report.json").write_text(json.dumps(result, indent=2))
    with (root / "per_subject.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(subject_rows[0]))
        writer.writeheader()
        writer.writerows(subject_rows)
    body = '<h1>Private reconstruction acceptance review</h1><div class="notice"><b>Geometry research improvement verified. Visual acceptance failed; Berkan review pending.</b><p>Selected robust 51-point fitting with shape prior 0.0001, weak perspective, shared identity and per-view nuisance. No production promotion, clinical accuracy, millimeter scale, approved anatomical mapping, or personal likeness claim. No commit or push.</p></div>'
    body += "<p>102 identities / 510 original 1350×1350 RGB images. Face Research Lab London Set v5, CC BY 4.0; preserved archive and manifest. Development 62, validation 20, locked test 20. Original cache was pre-existing for all splits; this protocol opened locked observations only after frozen selection and used one final evaluation receipt.</p>"
    body += '<p><a href="report.json">Machine-readable results</a> · <a href="per_subject.csv">Per-subject CSV</a> · <a href="selection.frozen.json">Frozen selection / paired confidence intervals</a> · <a href="final_protocol.frozen.json">Final protocol</a> · <a href="locked_once.receipt.json">Single-use receipt</a> · <a href="locked_completion.json">Completion proof</a></p>'
    body += "<p>Local and remote feature-branch HEAD verified: experiment/flame2023-open-pipeline, b1fd3c79e12dab1670f3f41bfc31dc947adab132. All work remains uncommitted. London dataset: DeBruine &amp; Jones, Face Research Lab London Set, v5, CC BY 4.0. FLAME 2023 Open attribution and MediaPipe model provenance are retained in the private source records; no restricted MICA/DECA/EMOCA weights were introduced.</p>"
    body += "<h2>Geometry: controlled held-out comparison</h2><p>One shared identity; identical common source roles across candidates. Held-out identity frozen; only rigid root pose and weak camera optimized for 100 steps. Expression, jaw, neck and gaze neutral. Core error uses source-view IOD; automatic profile error uses source crop width. All values are normalized 2D error, lower is better. No FLAME-generated pseudo-ground-truth was used as independent truth.</p>"
    rows = []
    for split, group in geometry.items():
        for name, m in group["candidates"].items():
            rows.append(
                [
                    split,
                    name,
                    m["nose"]["subjects"],
                    m["nose"]["candidate_mean"],
                    m["non_nasal"]["candidate_mean"],
                    100 * m["nose"]["improvement_fraction"],
                    m["nose"]["regressed_subjects"],
                    m["non_nasal"]["regressed_subjects"],
                ]
            )
    body += table(
        [
            "Split",
            "Candidate",
            "N",
            "Nasal NME",
            "Non-nasal NME",
            "Nose gain vs13 (%)",
            "Nose regressions",
            "Face regressions",
        ],
        rows,
    )
    body += "<details><summary>Visible 2D fitting-anchor coverage, independently by role</summary><p>Invisible or unavailable anchors count as unobserved. Fractions use every image in the split and the full mapping size; they do not represent physical surface coverage.</p>"
    body += (
        table(
            ["Split", "Role", "Mapping", "Visible anchors", "Possible anchors", "Observed fraction"],
            [
                [
                    sp,
                    role,
                    mapping,
                    values["visible_anchor_total"],
                    values["possible_anchor_total"],
                    values["population_observed_fraction"],
                ]
                for sp, roles in observation_coverage.items()
                for role, mappings in roles.items()
                for mapping, values in mappings.items()
            ],
        )
        + "</details>"
    )
    body += "<p>The regional nasal PCA stage gave negligible benefit. Stronger prior regressed scores; lower prior improved development and validation beyond robust51. The photo-contour pilot improved six manual-profile nasal holdouts by less than 1%, below the material-effect gate, and was rejected before validation. No local displacement field was promoted; a validated profile/contour constraint is still lacking. Camera and mapping were not independently certified.</p>"
    body += "<p>The lower prior improves the primary common-view score but does not materially improve manually scored profiles versus robust51 (0.038282 versus 0.038232 nasal NME). That distinction prevents an unsupported claim that nasal depth or silhouette has been solved.</p>"
    body += "<h2>Detection and usable observation coverage</h2><p>Detection, quality acceptance, and geometric eligibility are distinct. Per-role denominators include every image in each split; accepted observations need at least four visible anchors and three non-nasal anchors in both mappings for fitting.</p>"
    body += table(
        ["Split", "Role", "Total", "Single face", "Valid landmarks", "Quality accepted", "Geometry usable"],
        [
            [sp, role, c["total"], c["single_face"], c["valid"], c["accepted"], c["geometry_usable"]]
            for sp, d in coverage.items()
            for role, c in d.items()
        ],
    )
    body += "<p>Direct FaceDetector at threshold 0.5 found a face in 62/62 right and 62/62 left development profiles. Combined FaceLandmarker returned only 6 right and 5 left raw valid outputs. Presence threshold 0.01 recovered 19 right and 14 left accepted outputs, but manual agreement showed substantial errors on some recovered cases. This suggests landmark/presence or combined ROI failure, with graph preprocessing differences as a caveat. Default confidence thresholds remain 0.5; recovered points were not promoted to benchmark truth.</p>"
    body += "<details><summary>All five view errors, including unmeasured profile groups</summary>"
    body += (
        table(
            ["Split", "Candidate", "Role", "Nose N", "Nose", "Non-nasal N", "Non-nasal"],
            [
                [
                    sp,
                    n,
                    role,
                    m["nose"]["measured_subjects"],
                    m["nose"]["mean"],
                    m["non_nasal"]["measured_subjects"],
                    m["non_nasal"]["mean"],
                ]
                for sp, g in geometry.items()
                for n, rs in g["per_role"].items()
                for role, m in rs.items()
            ],
        )
        + "</details>"
    )
    body += "<details><summary>Eye, cheek, jaw and ear-boundary errors and regressions</summary><p>Non-nasal aggregate improvements can mask local regressions. These proxies use unverified detector/surface correspondences; the ear-boundary group is not an independently annotated ear surface.</p>"
    regional_rows = []
    for sp in reports:
        for region in ("eye", "cheek", "jaw", "ear_boundary"):
            for role in coverage[sp]:
                base = geometry[sp]["per_role"]["baseline_13"][role][region]
                case = geometry[sp]["per_role"][selected][role][region]
                gain = (
                    None
                    if base["mean"] is None or case["mean"] is None
                    else 100 * (1 - case["mean"] / base["mean"])
                )
                regional_rows.append(
                    [sp, role, region, case["measured_subjects"], base["mean"], case["mean"], gain]
                )
    body += (
        table(["Split", "Role", "Region", "N", "13-point", "Selected", "Gain (%)"], regional_rows)
        + "</details>"
    )
    body += '<h2>Manual profile subset and rejected contour experiment</h2><p>Three development identities selected from automatic-failure strata before geometry scores. Six original-image SHA-bound profiles; six visible anchors per view, hidden anchors invisible. Separate nasion-to-chin image-plane normalization. Agent annotations remain unverified and are not approved 3D anatomy.</p><img src="manual_annotation_contact.png" alt="All six manual annotations">'
    body += table(
        ["Candidate", "Profile nasal NME", "Profile non-nasal NME", "Profile images"],
        [
            [
                name,
                mean([case["by_role"][role]["nose"] for role in ("right_profile", "left_profile")]),
                mean([case["by_role"][role]["non_nasal"] for role in ("right_profile", "left_profile")]),
                6,
            ]
            for group in result["manual_profile_experiments"].values()
            for name, case in group.items()
        ],
    )
    for name in ["manual_multiview", "manual_selected", "profile_geometry_pilot_v2"]:
        body += f'<p><a href="{name}/report.json">{name}: full per-subject, per-view results</a></p>'
    for p in sorted(root.glob("manual_panel_*.html")):
        body += f'<p><a href="{p.name}">{p.stem}: offline annotation panel</a></p>'
    body += "<h2>Texture evaluated separately on fixed geometry</h2><p>Within each split/mask comparison, source files, geometry, cameras, view/normal weights and photometric policy are identical; only face versus hybrid source masks differ. Development texture uses frozen robust51; validation/test use selected lower-prior geometry. Do not interpret cross-split texture differences as a controlled geometry comparison.</p>"
    body += table(
        ["Split", "Mask", "N", "Photo fraction", "Face", "Ears", "Scalp", "Neck", "Conflict texels"],
        [
            [
                sp,
                mode,
                t["subjects"],
                m["photo_fraction"],
                *[m["region_coverage"][x] for x in ["face", "ears", "scalp", "neck"]],
                m["conflicts"],
            ]
            for sp, t in texture.items()
            for mode, m in t["modes"].items()
        ],
    )
    body += '<p>Hybrid is retained as the existing experimental baseline; visible cheeks/ear/neck patch seams fail acceptance. Gray posterior/scalp/neck areas are unobserved. Hair is a 2D texture approximation, not hair geometry. UV seam padding is excluded from observed coverage. No clothing/background or unseen details were synthesized.</p><img src="validation_texture_initial_visual.png" alt="Validation texture visual defects">'
    body += '<p><a href="texture_diagnostics.html">UV masks, observed/unobserved maps, dominant source and conflict diagnostics</a></p>'
    body += '<figure><img src="locked_texture_visual.png" alt="Final locked texture diagnostic orbits"><figcaption>Final test exports, first six identities; profile renders are inferred orbits, not source photographs. Visible texture defects remain.</figcaption></figure>'
    body += "<h2>Visual cases: original views, same-camera clay and texture comparisons</h2><p>First two development/validation identities and highest nasal-error identity in each were selected for detailed inspection. All source-camera overlays use held-out identities; yellow lines join source observations to red projected anchors. Rendered profile/underside orbits are inferred views. Each image below links to full resolution. Detailed source files remain private.</p>"
    for dest in sorted((root / "visuals").iterdir()):
        if not dest.is_dir():
            continue
        body += "<details><summary>" + html.escape(dest.name) + "</summary>"
        for p in sorted(dest.glob("*")):
            if p.suffix not in {".png", ".jpg"}:
                continue
            rel = p.relative_to(root).as_posix()
            body += f'<figure><a href="{rel}"><img loading="lazy" src="{rel}" alt="{html.escape(p.stem)}"></a><figcaption>{html.escape(p.stem)}</figcaption></figure>'
        body += "</details>"
    body += "<h2>Pose consistency, mesh integrity and reproducibility</h2><p>Pose consistency compares fitted root Euler yaw with detector-estimated yaw, not calibrated pose truth. Saved full-fit axis-angle Y labels are superseded by actual rotation-matrix yaw in report.json. Local pose norm and camera parameters are recorded per source view. All candidate folds are checked for collapsed/inverted triangles, invalid normals and topology defects. FLAME template boundaries are retained; no watertightness claim or exhaustive self-intersection certification.</p>"
    body += table(
        ["Split", "Candidate", "Mean absolute detector yaw difference (deg)"],
        [
            [sp, n, m["mean_abs_detector_difference_deg"]]
            for sp, ns in pose_summary.items()
            for n, m in ns.items()
        ],
    )
    body += "<p>Deterministic development replay: three identities, 69 saved parameter arrays/files compared, all bit-identical. Selection used 2,000 paired subject bootstrap samples and required development/validation nasal gain with non-nasal regression bounded at 2%. Individual regressions remain fully reported.</p>"
    body += table(
        [
            "Split",
            "Candidate",
            "Checked meshes",
            "Collapsed",
            "Inverted",
            "Invalid normals",
            "Nonmanifold",
            "Winding defects",
        ],
        [
            [
                sp,
                name,
                c["checked_meshes"],
                *[
                    c["defect_totals"][key]
                    for key in (
                        "collapsed_faces",
                        "inverted_relative_to_reference",
                        "invalid_vertex_normals",
                        "nonmanifold_edges",
                        "inconsistent_internal_edge_winding",
                    )
                ],
            ]
            for sp, group in integrity.items()
            for name, c in group.items()
        ],
    )
    body += '<h2>Berkan: separate final subject-specific evaluation</h2><p>London performance does not prove Berkan likeness. The latest three-view personal failure was reproduced separately (shape norm 7.47862, observed texture fraction 0.53517). The older five-upload set shares core-image hashes but includes two profile uploads: right profile failed detection; left profile was accepted near −65.5°. These are not equivalent capture sets. Neither supplies a validated 70–80° profile-supported clinical result.</p><p><a href="personal_three/index.html">Selected configuration: existing three photos</a> · <a href="personal_five_upload/index.html">Selected configuration: existing five uploads</a> · <a href="../goal-acceptance/run-20261206-01/index.html">Original personal reproduction and controlled ablations</a></p>'
    body += table(
        [
            "Personal set",
            "Accepted source roles",
            "Nasal held-out mean",
            "Non-nasal held-out mean",
            "Photo fraction",
            "Shape norm",
        ],
        [
            [
                name,
                ", ".join(case["roles"]),
                mean([v["nose"][0] for v in case["holdouts"].values()]),
                mean([v["non_nasal"][0] for v in case["holdouts"].values()]),
                case["texture"]["photo_fraction"],
                case["shape_norm"],
            ]
            for name, group in result["personal_evaluations"].items()
            for case in group.values()
        ],
    )
    body += "<p>The three-photo result has no robust personal holdout score. Its depth/profile remains inferred. The four accepted views from five uploads permit a separate frozen-identity consistency test; this does not validate the skipped right profile or establish likeness.</p>"
    body += table(
        ["Existing personal four-view comparison", "Nasal NME", "Non-nasal NME"],
        [
            [
                name,
                mean([v["nose"][0] for v in case["holdouts"].values()]),
                mean([v["non_nasal"][0] for v in case["holdouts"].values()]),
            ]
            for name, case in result["personal_same_policy_baselines"].items()
        ]
        + [
            [
                "London-selected lower-prior hybrid",
                mean(
                    [
                        v["nose"][0]
                        for v in next(iter(result["personal_evaluations"]["personal_five_upload"].values()))[
                            "holdouts"
                        ].values()
                    ]
                ),
                mean(
                    [
                        v["non_nasal"][0]
                        for v in next(iter(result["personal_evaluations"]["personal_five_upload"].values()))[
                            "holdouts"
                        ].values()
                    ]
                ),
            ]
        ],
    )
    body += "<p>On this separate personal set the selected configuration gives about 1.9% lower nasal and 3.0% lower non-nasal error than the previous robust51 fit. It still has higher non-nasal error than uniform51. These small consistency gains do not establish better likeness. The experimental default remains unchanged; the lower prior is available through an explicit configuration override.</p>"
    body += "<h2>Verification, safety and review status</h2><p>Native Apple M4 CPU pipeline; original licensed FLAME/MediaPipe/Selfie models reused. No remote photo inference, dataset/model redownload, or archive/cache overwrite. Production remains unverified/disabled: production_allowed=false, editable_mesh=false, mm_to_world=null; nose tools disabled. Existing CUDA path retained; MPS not promoted.</p>"
    e2e = result["real_photo_e2e"]
    body += table(
        ["Final personal E2E", "Measured value"],
        [
            ["Backend seconds", e2e["timings"]["total_backend_ms"] / 1000],
            ["Upload to viewer seconds", e2e["upload_to_viewer_ms"] / 1000],
            ["Matching GLB SHA-256", e2e["matching_glb_sha256"]],
            [
                "Remote requests / page errors / leftover inputs",
                str([e2e["remote_requests"], e2e["page_errors"], e2e["leftover_inputs"]]),
            ],
        ],
    )
    for name in [
        "pytest.log",
        "ruff-final.log",
        "frontend-build.log",
        "parity-native.log",
        "head.log",
        "normals.log",
        "personal_e2e_diagnostic.log",
        "personal_e2e_diagnostic/report.json",
        "locked_once.log",
    ]:
        if (root / name).exists():
            body += f'<p><a href="{name}">{name}</a></p>'
    body += "<p>333 tests passed, 2 skipped; Ruff passed; frontend typecheck/build passed; deformation parity 352/352; head checks 10/10; normals checks passed. Local E2E status and GLB hash binding are in the linked machine-readable results. Two failed browser runs are preserved separately; a diagnostic repeat completed successfully. No new remote CI was triggered because no commit/push is authorized.</p>"
    body += '<p><a href="privacy_audit.json">Privacy/static/build hash audit</a> · <a href="final_code_provenance.json">Changed files, purposes and final source hashes</a> · <a href="page_review.json">Private page and image-loading verification</a></p>'
    body += (
        "<h2>Remaining acceptance limits</h2><ul>"
        + "".join("<li>" + html.escape(v) + "</li>" for v in result["limitations"])
        + "</ul><p>Berkan review is required before any commit or push. This report does not approve personal likeness or anatomical accuracy. Algorithm development used the existing dataset and did not require new personal photographs.</p>"
    )
    (root / "index.html").write_text(page(body))
    diagnostics = '<h1>Private texture diagnostics</h1><p>Only original-image observations; neutral means unobserved. Development robust51 geometry; validation/test selected lower-prior geometry. Same geometry within each mask pair. Coverage is not accuracy.</p><a href="index.html">Return to acceptance report</a>'
    for folder in ("development_texture", "validation_texture", "locked_texture"):
        diagnostics += "<h2>" + folder + "</h2>"
        for dest in sorted((root / folder).iterdir()):
            images = sorted(dest.glob("*/*.png")) if dest.is_dir() else []
            if not images:
                continue
            diagnostics += "<details><summary>" + dest.name + "</summary>"
            for p in images:
                rel = p.relative_to(root).as_posix()
                diagnostics += f'<figure><img loading="lazy" width="650" src="{rel}" alt="{p.parent.name} {p.stem}"><figcaption>{p.parent.name} {p.stem}</figcaption></figure>'
            diagnostics += "</details>"
    (root / "texture_diagnostics.html").write_text(page(diagnostics))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    assemble(parser.parse_args().root)
