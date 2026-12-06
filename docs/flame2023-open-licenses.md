# FLAME pipeline provenance and third-party notices

The FLAME 2023 Open binary is **not included** in this repository. It remains at the
user's private local path. SHA256:
`e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623`.
The filename, package README and embedded `supr_expression_metadata` were inspected.
No publisher checksum was available; this pins the supplied local bytes rather than
claiming independent publisher signature verification.

FLAME 2023 Open: Max Planck Institute for Intelligent Systems / Max-Planck-Gesellschaft.
Official source https://flame.is.tue.mpg.de/; official Open license section:
https://flame.is.tue.mpg.de/modellicense.html. Model licensed CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/. Consult the complete official terms.
Other FLAME versions are not covered by the Open license.

Required citation: Li, T., Bolkart, T., Black, M. J., Li, H., & Romero, J. (2017).
*Learning a model of facial shape and expression from 4D scans*. ACM Transactions
on Graphics (SIGGRAPH Asia), 36(6), 194:1–194:17.
https://doi.org/10.1145/3130800.3130813

Changes: the supplied model file is unmodified. Original code in `ai/flame2023/`
implements differentiable decoding, fits parameters, generates UV seam copies and
projects the subject's own photos. Generated/fitted geometry is a derivative and must
retain attribution/license/change notices when distributed as permitted. No upstream
FLAME code, landmark embedding, ROI mask, UV layout or texture asset was imported.
Do not infer their licenses from the model's CC BY license. No pretrained photo-to-FLAME
regressor, MICA, DECA, EMOCA checkpoint or paid reconstruction API is used.

Dataset: DeBruine & Jones (2017), *Face Research Lab London Set*, v5,
https://doi.org/10.6084/m9.figshare.5047666.v5, CC BY 4.0. See
[data inventory and limitations](data/london-face-set.md). No photos/annotations/private
outputs are redistributed here. It supplies 2D evidence, not 3D scan ground truth.

MediaPipe source code: Apache 2.0, https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE.
Face Landmarker float16/1 task is downloaded separately from the official Google CDN:
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
SHA256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`.
Google's [Face Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
links the [model bundle card](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker),
which identifies the bundle/submodels/geometry metadata and Apache 2.0 license. The
FaceMesh V2 card is also at
https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf.
This model detects observations; it is not a licensed FLAME anatomical correspondence.

MediaPipe SelfieMulticlass (`selfie_multiclass_256x256.tflite`) is **not** committed to
the repository; for local experimental preview full-head mode it is loaded only from a
checksum-pinned private file outside Git:
https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite
SHA256 `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0`, Apache 2.0
(Google MediaPipe SelfieMulticlass 256x256 model card; classes: `background`, `hair`,
`body-skin`, `face-skin`, `clothes`, `others`). Non-commercial third-party models/weights
evaluated offline during research (e.g. CelebAMask-HQ BiSeNet, 3DDFA_V2 300W-LP/BFM) are
excluded from this repository.

Direct runtime wheel license metadata was inspected locally:

| Package | Tested version | License metadata |
|---|---|---|
| PyTorch | 2.7.1 | BSD-3-Clause |
| NumPy | 1.26.4 | BSD redistribution text; retain bundled notices |
| SciPy | 1.13.1 | BSD redistribution text; retain bundled notices |
| Pillow | 10.2.0 | HPND |
| Trimesh | 4.12.2 | MIT |
| MediaPipe | 0.10.32 | Apache 2.0; native ARM64 wheel |
| opencv-contrib-python | 4.10.0.84 | Apache 2.0; retain wheel's third-party notices |
| FastAPI | 0.128.8 | MIT |
| Pydantic | 2.13.5 | MIT |
| Uvicorn | 0.39.0 | BSD-3-Clause |
| sounddevice | 0.5.1 | MIT |

The React/Three frontend and original dependencies keep their existing notices.
Preserve all installed wheel LICENSE/NOTICE files, including vendored dependencies;
these top-level metadata summaries do not relicense bundled code.

Historical PDF inspection tools in `/tmp/rhino-flame-venv` only (absent from the
current native environment snapshot): pypdf 5.9.0 (BSD-3-Clause),
PyMuPDF 1.25.5 (AGPL 3.0 or Artifex commercial license). PyMuPDF was used only to
inspect local source PDFs; it is not imported by the production pipeline, not included
in `requirements-flame.in`, and not required on C's inference host. JAX/jaxlib/SentencePiece belonged only to
the older MediaPipe 0.10.20 test environment; they are not current FLAME dependencies. Do not accidentally
ship the full QA environment as a permissively licensed production bundle.

The old FaceVerse code remains as legacy comparison code. Its checkpoint/texture
licensing remains unresolved and it is not a production dependency. The inherited
ICT-FaceKit generic head is mock-mode only, under its existing separate MIT notice.
Neither legacy nor mock assets are a fallback for a failed FLAME request.
