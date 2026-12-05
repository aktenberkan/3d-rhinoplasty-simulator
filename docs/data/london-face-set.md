# Face Research Lab London Set

DeBruine, L., & Jones, B. (2017). *Face Research Lab London Set*, version 5.
https://doi.org/10.6084/m9.figshare.5047666.v5 — CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/

Source verification: Figshare item https://figshare.com/articles/dataset/Face_Research_Lab_London_Set/5047666
and the author's protocol https://debruine.github.io/reprostim/ describe 102 adults,
1350×1350 colour images and five viewing directions. The full upstream release also
contains material absent from this selected ZIP. Do not imply that it is in our archive.

Local archive SHA-256:
`5f8414b3b89275d56e8d8d335e597c97583a65f265b7fc88be83024274103b54`.
Observed: 102 actual subject directories, 510 JPEGs, five per subject (`front.jpeg`,
`right45.jpeg`, `left45.jpeg`, `right_profile.jpeg`, `left_profile.jpeg`). Every file
decodes as 1350×1350 RGB. Zero missing views, duplicate image pixels or decode errors.
102 images contain EXIF. Ignore Apple metadata/resource forks and directories.
IDs have gaps; count directories rather than the numeric range.

This ZIP contains no scans, meshes, coefficients, calibration, landmarks or video.
Its labels are pose priors, not calibrated camera extrinsics. Detector landmarks
are observations, not independent anatomical truth. Reprojection/holdout NME is
2D evidence; it is not millimetric 3D anatomical accuracy. Do not train a supervised
3D residual on FLAME-generated pseudo-targets and call it independent truth.

The preparation tool uses SHA256(seed:subject) ordering, default seed 20261205,
and assigns 62 development, 20 validation and 20 locked-test subjects. All five
views of each identity stay together. Five subject-level folds are recorded for
optional later CV; no CV result has been measured. Do not tune on locked test.
The manifest maps anonymous IDs to ZIP members and must stay private outside Git.

```bash
python -m scripts.inspect_london_face_set ~/Downloads/photos.zip --output /private/data/london/inventory.json
python -m scripts.prepare_london_face_set ~/Downloads/photos.zip --output /private/data/london/manifest.json
python -m scripts.preprocess_london_face_set /private/data/london/manifest.json \
  --task /private/models/face_landmarker.task --output /private/data/london/qa
```

No extraction is needed. The scripts read the ZIP in place. Reports, observations,
contact sheets, manual annotations and rendered outputs remain outside every Git
checkout. No face processing service or telemetry is used. Publish only aggregate
metrics and code. Participant data follows the stricter event-only deletion rule.
