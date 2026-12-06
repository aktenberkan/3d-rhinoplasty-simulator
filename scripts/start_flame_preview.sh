#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${FLAME_PYTHON:-/tmp/rhino-flame-native/bin/python}"
FLAME_MODEL_PATH="${FLAME_MODEL_PATH:-$HOME/Models/FLAME2023/flame2023_Open.pkl}"
FACE_LANDMARKER_PATH="${FACE_LANDMARKER_PATH:-/tmp/face_landmarker.task}"
DEFAULT_DENSE_MAPPING="/tmp/flame2023-private/nose-review/mapping.preview_dense.unverified.v1.json"
if [[ -z "${FLAME_PREVIEW_LANDMARK_MAPPING:-}" ]]; then
  if [[ -f "$DEFAULT_DENSE_MAPPING" ]]; then
    FLAME_PREVIEW_LANDMARK_MAPPING="$DEFAULT_DENSE_MAPPING"
  else
    FLAME_PREVIEW_LANDMARK_MAPPING="/tmp/flame2023-private/nose-review/mapping.unverified.v1.json"
  fi
fi
FLAME_DEVICE="${FLAME_DEVICE:-cpu}"
DEFAULT_SEGMENTER_MODEL="/tmp/flame2023-private/models/selfie_multiclass_256x256.tflite"
EXPECTED_SEGMENTER_SHA="c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
FLAME_PREVIEW_SEGMENTER_MODEL="${FLAME_PREVIEW_SEGMENTER_MODEL:-$DEFAULT_SEGMENTER_MODEL}"
if [[ -z "${FLAME_PREVIEW_TEXTURE_MODE:-}" ]]; then
  if [[ -f "$FLAME_PREVIEW_SEGMENTER_MODEL" ]]; then
    ACTUAL_SEG_SHA="$(shasum -a 256 "$FLAME_PREVIEW_SEGMENTER_MODEL" | awk '{print $1}')"
    if [[ "$ACTUAL_SEG_SHA" != "$EXPECTED_SEGMENTER_SHA" ]]; then
      echo "Segmenter model SHA-256 mismatch: $ACTUAL_SEG_SHA != $EXPECTED_SEGMENTER_SHA" >&2
      exit 1
    fi
    FLAME_PREVIEW_TEXTURE_MODE="hybrid_fullhead"
  else
    FLAME_PREVIEW_TEXTURE_MODE="face_only"
  fi
fi
FLAME_PREVIEW_CAMERA_MODEL="${FLAME_PREVIEW_CAMERA_MODEL:-weak_perspective}"
FLAME_PREVIEW_STAGED_NASAL_REFINE="${FLAME_PREVIEW_STAGED_NASAL_REFINE:-0}"
FLAME_PREVIEW_CONTOUR_REFINE="${FLAME_PREVIEW_CONTOUR_REFINE:-1}"
FLAME_PREVIEW_TEXTURE_COMPLETION="${FLAME_PREVIEW_TEXTURE_COMPLETION:-1}"
PREVIEW_ROOT="${NOSE_PREVIEW_ROOT:-/tmp/flame2023-private/preview-runtime}"
API_PORT="${FLAME_PREVIEW_API_PORT:-8001}"
WEB_PORT="${FLAME_PREVIEW_WEB_PORT:-5173}"

EXPECTED_FLAME_SHA="e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623"
EXPECTED_TASK_SHA="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

for required in "$PYTHON_BIN" "$FLAME_MODEL_PATH" "$FACE_LANDMARKER_PATH" "$FLAME_PREVIEW_LANDMARK_MAPPING"; do
  if [[ ! -f "$required" ]]; then
    echo "Missing required local asset or runtime: $required" >&2
    exit 1
  fi
done

if [[ ! -d "$ROOT_DIR/apps/web/node_modules" ]]; then
  echo "Frontend dependencies missing in $ROOT_DIR/apps/web/node_modules; run: npm ci --prefix apps/web" >&2
  exit 1
fi

ACTUAL_FLAME_SHA="$(shasum -a 256 "$FLAME_MODEL_PATH" | awk '{print $1}')"
if [[ "$ACTUAL_FLAME_SHA" != "$EXPECTED_FLAME_SHA" ]]; then
  echo "FLAME model SHA-256 mismatch: $ACTUAL_FLAME_SHA != $EXPECTED_FLAME_SHA" >&2
  exit 1
fi

ACTUAL_TASK_SHA="$(shasum -a 256 "$FACE_LANDMARKER_PATH" | awk '{print $1}')"
if [[ "$ACTUAL_TASK_SHA" != "$EXPECTED_TASK_SHA" ]]; then
  echo "Face Landmarker SHA-256 mismatch: $ACTUAL_TASK_SHA != $EXPECTED_TASK_SHA" >&2
  exit 1
fi

mkdir -m 0700 -p "$PREVIEW_ROOT/inputs" "$PREVIEW_ROOT/outputs"

API_PID=""
WEB_PID=""
cleanup() {
  if [[ -n "$WEB_PID" ]] && kill -0 "$WEB_PID" 2>/dev/null; then
    kill "$WEB_PID" 2>/dev/null || true
  fi
  if [[ -n "$API_PID" ]] && kill -0 "$API_PID" 2>/dev/null; then
    kill "$API_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

export FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW=1
export FLAME_PREVIEW_DIAGNOSTIC_CAPTURE="${FLAME_PREVIEW_DIAGNOSTIC_CAPTURE:-0}"
export FLAME_MODEL_PATH
export FACE_LANDMARKER_PATH
export FLAME_PREVIEW_LANDMARK_MAPPING
export FLAME_PREVIEW_TEXTURE_MODE
export FLAME_PREVIEW_SEGMENTER_MODEL
export FLAME_PREVIEW_CAMERA_MODEL
export FLAME_PREVIEW_STAGED_NASAL_REFINE
export FLAME_PREVIEW_CONTOUR_REFINE
export FLAME_PREVIEW_TEXTURE_COMPLETION
export FLAME_DEVICE
export NOSE_PREVIEW_RUNTIME_ROOT="$PREVIEW_ROOT/inputs"
export NOSE_PREVIEW_OUTPUTS_ROOT="$PREVIEW_ROOT/outputs"
export NOSE_PREVIEW_ALLOWED_ORIGINS="http://localhost:${WEB_PORT},http://127.0.0.1:${WEB_PORT}"

echo "Starting LOCAL EXPERIMENTAL FLAME Preview API on http://127.0.0.1:${API_PORT} (device=${FLAME_DEVICE})..."
(
  cd "$ROOT_DIR"
  exec "$PYTHON_BIN" -m uvicorn services.api.compose_flame_preview:app --host 127.0.0.1 --port "$API_PORT" --workers 1
) &
API_PID=$!

"$PYTHON_BIN" - "$API_PORT" <<'PY'
import sys, time, urllib.request
port = sys.argv[1]
url = f"http://127.0.0.1:{port}/health"
for _ in range(50):
    try:
        with urllib.request.urlopen(url, timeout=1) as res:
            if res.status == 200:
                sys.exit(0)
    except Exception:
        time.sleep(0.2)
print("Preview API failed to become healthy on", url, file=sys.stderr)
sys.exit(1)
PY

echo "Starting Frontend on http://localhost:${WEB_PORT} (VITE_API_MODE=api, VITE_FLAME_PREVIEW=1)..."
echo "Cleanup private outputs anytime with: $PYTHON_BIN scripts/cleanup_flame_preview.py --all"
(
  cd "$ROOT_DIR/apps/web"
  exec env VITE_API_MODE=api VITE_API_BASE="http://127.0.0.1:${API_PORT}" VITE_FLAME_PREVIEW=1 \
    npm run dev -- --host 127.0.0.1 --port "$WEB_PORT"
) &
WEB_PID=$!

wait "$WEB_PID"
