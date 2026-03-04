#!/usr/bin/env bash
set -euo pipefail

PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
VENV_DIR="${VENV_DIR:-.venv}"
# Temporary until PR #2132 is merged:
# https://github.com/abetlen/llama-cpp-python/pull/2132
LLAMA_CPP_PYTHON_SPEC="${LLAMA_CPP_PYTHON_SPEC:-llama-cpp-python @ git+https://github.com/abetlen/llama-cpp-python.git@refs/pull/2132/head}"

echo "Creating uv virtual environment at ${VENV_DIR} (Python ${PYTHON_VERSION})..."
uv venv "${VENV_DIR}" --python "${PYTHON_VERSION}"

# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

echo "Installing llama-cpp-python with Metal support..."
export CMAKE_ARGS="${CMAKE_ARGS:--DGGML_METAL=ON -DLLAVA_BUILD=OFF}"

uv pip install --upgrade pip setuptools wheel
if [[ "${UV_NO_BUILD_ISOLATION:-0}" == "1" ]]; then
  echo "UV_NO_BUILD_ISOLATION=1 detected; installing build deps explicitly..."
  uv pip install scikit-build-core cmake ninja
fi
echo "Installing llama-cpp-python from: ${LLAMA_CPP_PYTHON_SPEC}"
uv pip install --upgrade --force-reinstall "${LLAMA_CPP_PYTHON_SPEC}"
uv pip install huggingface-hub

cat <<'EOF'
Setup complete.

Activate the environment:
  source .venv/bin/activate

Run the script with a local GGUF file:
  uv run python run_qwen3_gguf.py --model ./models/Qwen3.5-9B-Q4_K_M.gguf

Or download from Hugging Face:
  uv run python run_qwen3_gguf.py
EOF
