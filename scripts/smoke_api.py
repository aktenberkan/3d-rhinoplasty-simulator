"""Actual loopback HTTP smoke test with synthetic PNGs and no AI reconstruction."""

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image


def run():
    root = Path(__file__).resolve().parents[1]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="nose-smoke-") as directory:
        env = {
            **os.environ,
            "NOSE_RUNTIME_ROOT": str(Path(directory) / "inputs"),
            "NOSE_OUTPUTS_ROOT": str(Path(directory) / "outputs"),
        }
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "services.api.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-access-log",
            ],
            cwd=root,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5) as client:
                for _ in range(100):
                    if process.poll() is not None:
                        raise RuntimeError("API exited before startup")
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.05)
                else:
                    raise RuntimeError("API startup timeout")
                assert client.get("/health").json()["code"] == "adapter_unavailable"
                stream = io.BytesIO()
                Image.new("RGB", (128, 128), "gray").save(stream, format="PNG")
                files = {
                    name: ("synthetic.png", stream.getvalue(), "image/png")
                    for name in ("front", "right_45", "left_45")
                }
                start = time.perf_counter()
                response = client.post("/api/v1/reconstruct", files=files, data={"consent": "true"})
                upload_response_ms = (time.perf_counter() - start) * 1000
                assert response.status_code == 202
                job_id = response.json()["job_id"]
                for _ in range(100):
                    job = client.get("/api/v1/jobs/" + job_id).json()
                    if job["status"] == "failed":
                        break
                    time.sleep(0.01)
                assert job["status"] == "failed" and job["error_code"] == "adapter_unavailable"
                assert client.get("/api/v1/jobs/" + job_id + "/result").status_code == 409
                assert not list((Path(directory) / "inputs").glob("*"))
                return {
                    "case": "actual_http_synthetic_upload_unavailable_adapter",
                    "upload_response_ms": round(upload_response_ms, 3),
                    "backend_elapsed_ms": job["elapsed_ms"],
                    "status": "passed",
                    "reconstruction": "not_available",
                    "history": job["history"],
                }
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
