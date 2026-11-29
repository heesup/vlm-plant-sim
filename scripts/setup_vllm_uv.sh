#!/bin/bash
# =============================================================================
# Automated vLLM Nightly Environment Setup (uv-based)
# =============================================================================
# This script creates a clean Python 3.12 environment using 'uv' and installs
# vLLM nightly along with all dependencies for visual plant phenotyping.
#
# Usage:
#   chmod +x scripts/setup_vllm_uv.sh
#   ./scripts/setup_vllm_uv.sh
# =============================================================================

set -e

VENV_PATH="${HOME}/.venv-vllm-nightly"
export PATH="${HOME}/.local/bin:${PATH}"

# 1. Check for uv
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
fi

echo "Cleaning existing environment at ${VENV_PATH}..."
rm -rf "${VENV_PATH}"

echo "Creating new venv with Python 3.12..."
uv venv --python 3.12 "${VENV_PATH}"
source "${VENV_PATH}/bin/activate"

echo "Installing vLLM Nightly (CUDA 12.4)..."
uv pip install -U vllm --pre \
  --extra-index-url https://wheels.vllm.ai/nightly/cu124 \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match

echo "Installing specific transformers version..."
uv pip install "transformers==5.5.0" "setuptools>=77.0.3,<81"

echo "Installing additional inference dependencies..."
# These are required by prompt_generation.py and vllm_batch_inference.py
uv pip install \
    aiohttp \
    httpx \
    numpy \
    pandas \
    Pillow \
    opencv-python-headless \
    rasterio \
    geopandas \
    shapely \
    scikit-image \
    pvlib \
    requests \
    pytz \
    tqdm

echo "=========================================="
echo "✓ Environment setup complete!"
echo "Location: ${VENV_PATH}"
echo "=========================================="

# Verification
echo "Verifying installation..."
python -c "import importlib.metadata as m; print('vllm', m.version('vllm')); print('transformers', m.version('transformers')); print('torch', m.version('torch'))"
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

echo ""
echo "To use this environment manually:"
echo "source ${VENV_PATH}/bin/activate"
