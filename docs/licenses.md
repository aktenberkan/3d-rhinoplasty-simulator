# Third-party model and dependency licence register

Complete this file before the demo and before distributing or publishing any artifact. Do not infer checkpoint or training-data rights from source-code licences.

| Component | Exact version / commit | Source URL | Code licence | Checkpoint / weights licence | Training-data terms | Status / notes |
|---|---|---|---|---|---|---|
| FaceVerse V4 (candidate) | TBD | https://github.com/LizhenWangT/FaceVerse_v4 | Verify exact repository licence | Verify separately | Verify provenance and source dataset terms | Not cleared until all columns are checked |
| MediaPipe | TBD | https://github.com/google-ai-edge/mediapipe | Verify version licence | N/A / verify task asset separately | N/A | TBD |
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
