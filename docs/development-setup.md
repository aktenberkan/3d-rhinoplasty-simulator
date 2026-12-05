# Team Lead development setup

Verified on 5 December 2026: MacBook Air M4, 16 GB RAM, macOS 27.2.1; approximately 352 GiB free. Node 24.22.3/npm 11.19.1 were inspected and left unchanged. Person 2 owns the Node 22 frontend environment.

## Python decision and verified packages

Use CPython **3.9.25**, the newest 3.9 CPython build listed by installed uv 0.13.10. The pre-existing `.venv` was inspected and retained. System `/usr/bin/python3` (3.9.6) was not changed. Python 3.9 is EOL: this is an isolated, temporary private-network competition runtime, not a public production deployment.

The actual [FaceVerse V4 README](https://github.com/LizhenWangT/FaceVerse_v4/blob/master/README.md) and [requirements](https://github.com/LizhenWangT/FaceVerse_v4/blob/master/requirements.txt) were read via GitHub. File blob SHAs were `e35ef50af5e0fd48f5530a4a68a7b976f3aa33d0` and `abfdadeb6201cf4c976cd645e757f223c23765ac` respectively; these are file hashes, not a claimed repository commit. They require Python 3.9 and pin Pillow 10.2.0. That Pillow version is retained here to avoid an unnecessary common-runtime conflict. No AI dependencies were installed. Person 3 must still validate the combined environment with their real adapter on Windows.

SciPy is unnecessary for these NumPy algorithms. The plan's SciPy 1.14.1 suggestion requires Python >=3.10 ([PyPI](https://pypi.org/project/scipy/1.14.1/)); it is intentionally omitted. No CUDA, PyTorch, OpenCV, MediaPipe, checkpoint or model was installed on the Mac.

| Direct package | Installed version |
|---|---|
| FastAPI | 0.128.8 |
| Uvicorn | 0.39.0 |
| python-multipart | 0.0.20 |
| NumPy | 1.26.4 |
| Pillow | 10.2.0 |
| Trimesh | 4.12.2 |
| jsonschema | 4.25.1 |
| rfc3339-validator | 0.1.4 |
| pytest | 8.4.2 |
| HTTPX | 0.28.1 |
| Ruff | 0.17.6 |
| pip | 26.0.1 |

`requirements-api.txt` and `requirements-dev.txt` pin the full dependency closure, including Windows markers. `.in` files record direct dependencies; install the `.txt` locks. Runtime and dev locks use the same versions. Package metadata (`Requires-Python`) and actual import/execution tests verify Python 3.9 support. Updating locks is a deliberate review step, not part of startup.

## macOS / Linux

Check `uv --version` first. If uv is missing, the user-scoped installer can be downloaded for inspection, then run without sudo:

```bash
curl -LsSf https://astral.sh/uv/install.sh -o /tmp/uv-install.sh
less /tmp/uv-install.sh
sh /tmp/uv-install.sh
```

Inspect an existing `.venv/pyvenv.cfg` and interpreter before proceeding. Do not replace a teammate's AI environment. For a new environment only:

```bash
uv python install 3.9.25
uv venv --python 3.9.25 .venv
uv pip sync --python .venv/bin/python requirements-dev.txt
source .venv/bin/activate
python scripts/check_environment.py
python -m pip check
python -m pytest -q
python -m jsonschema --help
ruff check .
python scripts/benchmark.py --case sliders --iterations 30
python scripts/smoke_api.py
python -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000
```

For this sandbox, uv cache access required `UV_CACHE_DIR=/tmp/rhinoplasty-uv-cache`. Package download and loopback binding required sandbox escalation; neither changed system Python. `jsonschema --help` works with an upstream deprecation warning; application tests use `Draft202012Validator` directly, with `FormatChecker` and finite-number checks.

## Windows RTX 5070 host — commands to execute there

These are deployment instructions, **not a claim of a Windows execution test**. Obtain/review the Team Lead changes before checkout; uncommitted local Mac files are not available through GitHub. Do not pull into a dirty checkout.

Inspect PowerShell state and hardware:

```powershell
git status
git branch --show-current
py -0p
uv --version
nvidia-smi
Get-Volume | Select-Object DriveLetter,SizeRemaining,Size
```

If uv is unavailable, inspect the user-scoped installer from `https://astral.sh/uv/install.ps1`; install without administrator privileges. Inspect any existing `.venv\pyvenv.cfg`; do not replace it. For a new backend environment:

```powershell
uv python install 3.9.25
uv venv --python 3.9.25 .venv
uv pip sync --python .venv\Scripts\python.exe requirements-dev.txt
.\.venv\Scripts\python.exe scripts\check_environment.py
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m jsonschema --help
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe scripts\benchmark.py --case sliders --iterations 30
.\.venv\Scripts\python.exe scripts\smoke_api.py
$env:NOSE_ALLOWED_ORIGINS = "http://<M1-private-LAN-IP>:5173"
.\.venv\Scripts\python.exe -m uvicorn services.api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

The terminal `0.0.0.0` is a bind address; Person 2 uses `http://<Windows-private-LAN-IP>:8000`. Permit inbound TCP 8000 only for the private network profile and teammate IPs, using Windows Firewall's UI. No public forwarding/tunnel. No administrator/firewall changes are run by these instructions. CORS lists exact trusted origins, comma-separated; `*` is rejected.

Before adding AI dependencies, Person 3 compares actual upstream pins against the backend lock and runs a joint resolver/pip check in a separate candidate environment. Do not blindly `sync` the backend lock into an established AI environment: sync would remove extra AI packages. Install the reviewed combined requirements instead. RTX 5070/PyTorch binary support, native CPython 3.9 extension loading and inference VRAM remain Person 3's real-machine gates.

## Validation evidence

The project interpreter imported FastAPI, Uvicorn, multipart, NumPy, Pillow, Trimesh, jsonschema, HTTPX and pytest; NumPy dot product returned 11. `python -m pip check` reported no broken requirements. A second clean environment at `/tmp/rhinoplasty-clean-20261205` was installed offline from the exact dev lock and used to run the tests. See `team-lead-milestone-report.md` for the final test count and measurements.
