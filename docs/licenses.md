# Third-party model and dependency licence register

Complete this file before the demo and before distributing or publishing any artifact. Do not infer checkpoint or training-data rights from source-code licences.

| Component | Exact version / commit | Source URL | Code licence | Checkpoint / weights licence | Training-data terms | Status / notes |
|---|---|---|---|---|---|---|
| FaceVerse V4 (code) | commit `19c67cc4d7234b1ea7d55a185a2cb55fd49bb877` | https://github.com/LizhenWangT/FaceVerse_v4 | MIT (repo `LICENSE`, © 2024 Lizhen Wang); bundled parts: Sim3DR from 3DDFA_V2 (MIT), network code from Deep3DFaceRecon_pytorch (MIT) | see weight rows below | README: ResNet50 trained on FaceVerse rendering data + FFHQ (FFHQ is CC BY-NC-SA 4.0) | Code cleared (MIT). Weights NOT cleared |
| FaceVerse V4 model `faceverse_v4_2.npy` | downloaded 2026-12-05, SHA-256 `077df2658add90ea22ac9675967e38edf56170822c2a7acfe40bda55a9ed3702` | OneDrive link in upstream README (1drv.ms/u/c/b8eab7b1820a6fa4/EWJOsgG…) | — | **not stated / clarification required** (no licence file next to the download) | FaceVerse hybrid dataset (East Asian RGB-D + 3D scans, CVPR 2022) | Research/demo use only until organiser/author confirmation |
| FaceVerse V4 network `faceverse_resnet50.pth` | downloaded 2026-12-05, SHA-256 `9d57cbe82061694cccc40c44db6ab9d22dc72f4e9fc0f9c84197564bde4c9d98` | OneDrive link in upstream README (1drv.ms/u/c/b8eab7b1820a6fa4/ETfT_C9O…) | — | **not stated / clarification required** | FaceVerse renders + FFHQ (CC BY-NC-SA 4.0 → non-commercial provenance risk) | Not commercially cleared |
| MediaPipe | `mediapipe==0.10.20` (PyPI) | https://github.com/google-ai-edge/mediapipe | Apache 2.0 | `face_landmarker.task` (float16/latest) downloaded 2026-12-05 from storage.googleapis.com/mediapipe-models/…, SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`; check the Face Landmarker model card for asset terms | see model card | Library cleared; model asset terms to be confirmed from model card |
| MediaPipe Selfie Multiclass segmenter (EXPERIMENTAL, flag `RHINO_TEXTURE_SEGMENTATION`, default off) | `selfie_multiclass_256x256.tflite` float32/latest, downloaded 2026-12-05, SHA-256 `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0` (16 371 837 bytes); kept outside the repo | https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite · model card https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf (dated 2023-03-15, card PDF SHA-256 `59372fce0666d4c75b3877540fa77f80ac4b2a0f75e914711417f85fc490a9e6`) | Apache 2.0 (MediaPipe) | **Apache License 2.0, stated on the model card** ("LICENSED UNDER Apache License, Version 2.0") | Card: thousands of diverse subjects; out of scope: life-critical decisions, pixel-perfect masks, surveillance/identity recognition | Cleared per model card for this texture-masking use; labels from embedded `labels.txt` = card appendix (background, hair, body-skin, face-skin, clothes, others) |
| Pixel3DMM (EXPERIMENTAL, `RHINO_PIPELINE=flame`) | commit `fcd1fa973c7715b02a8948dfc679dff53cf85924` + `tools/pixel3dmm/pixel3dmm-local.patch`; kept outside the repo | https://github.com/SimonGiebenhain/pixel3dmm | **CC BY-NC 4.0** (README "License" section) | `uv.ckpt` SHA-256 `dff9d73feec47914b704759f57ebffb8c58d2aef550b426013fe31eae21707b8`, `normals.ckpt` SHA-256 `e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da` (links in upstream README); same CC BY-NC 4.0 | see upstream paper | **Non-commercial only**: hackathon prototype use; not for a product |
| FLAME 2023 Open head model (EXPERIMENTAL) | `flame2023_Open.pkl`, downloaded 2026-12-06, SHA-256 `e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623`; kept outside the repo | https://flame.is.tue.mpg.de (free account) | — | CC-BY-4.0 as stated on the FLAME download page (bundled readme PDF not machine-checked) | MPI scan data | Attribution required on exported FLAME-derived meshes. FLAME 2020/2023 (non-Open, MPI non-commercial licence) are also downloaded locally but **not used** |
| Pixel3DMM preprocessing weights (PIPNet, MICA, insightface antelopev2/buffalo_l) | Google Drive ids in `tools/pixel3dmm/setup.sh` | upstream Pixel3DMM install script | per upstream project | **not stated / clarification required** (insightface model packs are non-commercial research) | — | MICA is skipped at runtime (`PIXEL3DMM_SKIP_MICA`); others run in preprocessing |
| PyTorch / torchvision | `torch==2.7.1+cu128`, `torchvision==0.22.1+cu128` | https://download.pytorch.org/whl/cu128 | BSD-3-Clause | N/A | N/A | Cleared |
| trimesh | `4.12.2` | https://github.com/mikedh/trimesh | MIT | N/A | N/A | Cleared (GLB export) |
| Three.js | TBD | https://github.com/mrdoob/three.js | Verify exact version licence | N/A | N/A | TBD |
| FastAPI | TBD | https://github.com/fastapi/fastapi | Verify exact version licence | N/A | N/A | TBD |

For every downloaded model file, record the exact URL, filename, SHA-256, date, repository commit, model-card/licence URL, and any restrictions. If a right is not clearly stated, write `not stated / clarification required`; do not label it commercially unrestricted.

## Team Lead dependency inventory — installed 5 December 2026

Exact installed distribution metadata was inspected locally. The table reports metadata licence identifiers/classifiers, not a separate legal clearance. Full notices remain in installed distributions and must accompany redistribution. No model weight rights follow from these package licences.

| Distribution | Version | Reported licence / status |
|---|---|---|
| annotated-doc | 0.0.5 | MIT |
| annotated-types | 0.7.0 | MIT License |
| anyio | 4.12.1 | MIT |
| attrs | 26.1.0 | MIT |
| certifi | 2026.11.20 | MPL-2.0 |
| click | 8.1.8 | BSD License |
| exceptiongroup | 1.3.2 | MIT License |
| fastapi | 0.128.8 | MIT |
| h11 | 0.16.0 | MIT |
| httpcore | 1.0.9 | BSD-3-Clause |
| httpx | 0.28.1 | BSD-3-Clause |
| idna | 3.20 | BSD-3-Clause |
| iniconfig | 2.1.0 | MIT |
| jsonschema | 4.25.1 | MIT |
| jsonschema-specifications | 2025.9.1 | MIT |
| numpy | 1.26.4 | BSD-3-Clause project; wheel bundles additional notices — review full licence |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause |
| pillow | 10.2.0 | HPND |
| pip | 26.0.1 | MIT |
| pluggy | 1.6.0 | MIT |
| pydantic | 2.13.5 | MIT |
| pydantic_core | 2.46.5 | MIT |
| Pygments | 2.21.0 | BSD-2-Clause |
| pytest | 8.4.2 | MIT |
| python-multipart | 0.0.20 | Apache-2.0 |
| referencing | 0.36.2 | MIT |
| rfc3339-validator | 0.1.4 | MIT license |
| rpds-py | 0.27.1 | MIT |
| ruff | 0.17.6 | MIT |
| six | 1.17.0 | MIT |
| starlette | 0.49.3 | BSD-3-Clause |
| tomli | 2.5.0 | MIT |
| trimesh | 4.12.2 | The MIT License (MIT) |
| typing-inspection | 0.4.2 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |
| uvicorn | 0.39.0 | BSD-3-Clause |

Windows-only colorama 0.4.6 is locked but not installed on this Mac; its distribution licence still needs review on the Windows host.

## Upstream model evidence and outstanding rights

The actual FaceVerse V4 README, requirements and LICENSE were read through the GitHub connector. Source LICENSE is MIT (copyright Lizhen Wang, 2024); file blob SHA `3a1b7804bb61e6faa7e3501a0b588391b3c0c4f1`. Source: [upstream LICENSE](https://github.com/LizhenWangT/FaceVerse_v4/blob/master/LICENSE). README names FaceVerse-rendering and FFHQ training inputs. This establishes only the inspected source-code statement and reported provenance; checkpoint and dataset permission are not cleared.

No checkpoint, task bundle or model was downloaded. Therefore model filename/checksum/downloaded-file terms and actual model repository commit remain pending Person 3. README/requirements blob hashes are recorded in `development-setup.md` and must not be mistaken for a model repository commit. MediaPipe, PyTorch and Three.js are not installed or licence-verified by this Team Lead environment. Retain the earlier candidate register until their owners supply actual versions/terms.

Python 3.9 and the upstream-compatible Pillow pin are temporary compatibility decisions, not a security support claim. The API must remain local/private-network only.
