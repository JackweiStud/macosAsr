#!/usr/bin/env bash
# Bootstrap standalone Python 3.12 + MLX runtime into Application Support for macosAsr.app
set -euo pipefail

SUPPORT_DIR="${MACOSASR_APP_SUPPORT_DIR:-${HOME}/Library/Application Support/macosAsr}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${MACOSASR_REQUIREMENTS_FILE:-}" && -f "${MACOSASR_REQUIREMENTS_FILE}" ]]; then
  REQ_FILE="${MACOSASR_REQUIREMENTS_FILE}"
elif [[ -f "${SCRIPT_DIR}/python/requirements.txt" ]]; then
  REQ_FILE="${SCRIPT_DIR}/python/requirements.txt"
elif [[ -f "${SCRIPT_DIR}/../requirements.txt" ]]; then
  REQ_FILE="${SCRIPT_DIR}/../requirements.txt"
else
  echo "[bootstrap] ERROR: requirements.txt not found." >&2
  exit 1
fi

VENV_DIR="${SUPPORT_DIR}/venv"
BIN_DIR="${SUPPORT_DIR}/bin"
LOG_DIR="${SUPPORT_DIR}/log"
STAMP_FILE="${VENV_DIR}/.runtime-stamp"
LOG_FILE="${LOG_DIR}/bootstrap.log"

mkdir -p "$SUPPORT_DIR" "$BIN_DIR" "$LOG_DIR"

REQ_HASH="$(shasum -a 256 "$REQ_FILE" | awk '{print $1}')"

if [[ -x "${VENV_DIR}/bin/python" && -f "$STAMP_FILE" ]]; then
  if [[ "$(cat "$STAMP_FILE" 2>/dev/null || true)" == "$REQ_HASH" ]]; then
    if "${VENV_DIR}/bin/python" -c "import mlx, mlx_audio, numpy, sounddevice, onnxruntime" >/dev/null 2>&1; then
      exit 0
    fi
  fi
fi

# Mirror stdout/stderr to bootstrap.log for diagnostics.
exec > >(tee -a "$LOG_FILE") 2>&1
echo "=== [bootstrap] $(date -u '+%Y-%m-%dT%H:%M:%SZ') starting runtime setup ==="

find_uv() {
  local candidates=(
    "$(command -v uv 2>/dev/null || true)"
    "${BIN_DIR}/uv"
    "/opt/homebrew/bin/uv"
    "/usr/local/bin/uv"
    "${HOME}/.local/bin/uv"
    "${HOME}/.cargo/bin/uv"
  )
  for c in "${candidates[@]}"; do
    if [[ -n "$c" && -x "$c" ]]; then
      echo "$c"
      return 0
    fi
  done
  return 1
}

download_uv() {
  local tmp_dir
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' RETURN
  local gh_url="https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-apple-darwin.tar.gz"
  local mirror_url="https://ghfast.top/${gh_url}"
  local archive="${tmp_dir}/uv.tar.gz"

  echo "[bootstrap] Downloading uv package manager..."
  if curl -fsSL --connect-timeout 5 --max-time 60 "$gh_url" -o "$archive"; then
    :
  elif curl -fsSL --connect-timeout 8 --max-time 90 "$mirror_url" -o "$archive"; then
    echo "[bootstrap] Downloaded uv via mirror."
  else
    echo "[bootstrap] ERROR: Failed to download uv from GitHub and mirror." >&2
    return 1
  fi

  tar -xzf "$archive" -C "$tmp_dir"
  local found_uv
  found_uv="$(find "$tmp_dir" -type f -name uv | head -n 1)"
  if [[ -z "$found_uv" ]]; then
    echo "[bootstrap] ERROR: uv binary missing inside archive." >&2
    return 1
  fi
  cp "$found_uv" "${BIN_DIR}/uv"
  chmod +x "${BIN_DIR}/uv"
  echo "${BIN_DIR}/uv"
}

UV_BIN="$(find_uv || true)"
if [[ -z "$UV_BIN" ]]; then
  UV_BIN="$(download_uv)"
fi
echo "[bootstrap] Using uv: $UV_BIN"

echo "[bootstrap] Creating Python 3.12 virtual environment at ${VENV_DIR}..."
if ! "$UV_BIN" venv --python 3.12 --allow-existing "$VENV_DIR"; then
  echo "[bootstrap] Retrying Python 3.12 setup via mirror..."
  UV_PYTHON_INSTALL_MIRROR="https://ghfast.top/https://github.com/astral-sh/python-build-standalone/releases/download" \
    "$UV_BIN" venv --python 3.12 --allow-existing "$VENV_DIR"
fi

HF_MODE="${MACOSASR_HF_ENDPOINT_MODE:-auto}"
USE_TUNA=0
if [[ "$HF_MODE" == "mirror" ]]; then
  USE_TUNA=1
elif [[ "$HF_MODE" == "auto" ]]; then
  if ! curl -fsSI --connect-timeout 3 --max-time 5 "https://pypi.org/simple/" >/dev/null 2>&1; then
    USE_TUNA=1
  fi
fi

echo "[bootstrap] Installing MLX & audio dependencies..."
if [[ "$USE_TUNA" == "1" ]]; then
  echo "[bootstrap] Using Tsinghua PyPI mirror..."
  "$UV_BIN" pip install --python "${VENV_DIR}/bin/python" \
    --index-url "https://pypi.tuna.tsinghua.edu.cn/simple" \
    --extra-index-url "https://pypi.org/simple" \
    -r "$REQ_FILE"
else
  if ! "$UV_BIN" pip install --python "${VENV_DIR}/bin/python" -r "$REQ_FILE"; then
    echo "[bootstrap] Default PyPI failed; retrying with Tsinghua PyPI mirror..."
    "$UV_BIN" pip install --python "${VENV_DIR}/bin/python" \
      --index-url "https://pypi.tuna.tsinghua.edu.cn/simple" \
      --extra-index-url "https://pypi.org/simple" \
      -r "$REQ_FILE"
  fi
fi

"${VENV_DIR}/bin/python" -c "import mlx, mlx_audio, numpy, sounddevice, onnxruntime"
printf '%s\n' "$REQ_HASH" > "$STAMP_FILE"
echo "=== [bootstrap] runtime ready ==="
