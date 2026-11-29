#!/usr/bin/env bash
set -euo pipefail

# Update (or bootstrap) a vLLM nightly virtualenv for farm.
# Defaults follow the Gemma4 recipe indexes.

VENV_PATH="${VENV_PATH:-$HOME/.venv-vllm-nightly}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CUDA_WHEEL_TAG="${CUDA_WHEEL_TAG:-cu129}"
PIN_TRANSFORMERS="${PIN_TRANSFORMERS:-4.57.1}"
WITH_AUDIO="${WITH_AUDIO:-0}"

usage() {
    cat <<'EOF'
Usage: scripts/update_vllm_nightly_farm.sh [options]

Options:
  --venv PATH              Virtualenv path (default: ~/.venv-vllm-nightly)
  --python BIN             Python executable for venv creation (default: python3)
  --cuda-tag TAG           Nightly CUDA wheel tag (default: cu129)
    --transformers VERSION   Transformers pin (default: 4.57.1)
  --with-audio             Install vllm[audio] instead of vllm
  -h, --help               Show this help

Examples:
  bash scripts/update_vllm_nightly_farm.sh
  bash scripts/update_vllm_nightly_farm.sh --cuda-tag cu130
  bash scripts/update_vllm_nightly_farm.sh --with-audio
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv)
            VENV_PATH="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --cuda-tag)
            CUDA_WHEEL_TAG="$2"
            shift 2
            ;;
        --transformers)
            PIN_TRANSFORMERS="$2"
            shift 2
            ;;
        --with-audio)
            WITH_AUDIO=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            exit 2
            ;;
    esac
done

echo "[1/5] Ensuring virtualenv exists: ${VENV_PATH}"
if [[ ! -x "${VENV_PATH}/bin/python" ]]; then
    "${PYTHON_BIN}" -m venv "${VENV_PATH}"
fi

# shellcheck disable=SC1090
source "${VENV_PATH}/bin/activate"

if ! python -m pip --version >/dev/null 2>&1; then
    echo "[2/5] pip not found in venv, bootstrapping with ensurepip"
    python -m ensurepip --upgrade
fi

echo "[2/5] Upgrading pip tooling with compatible setuptools"
python -m pip install -U "pip<26" "setuptools>=77.0.3,<81" wheel

VLLM_SPEC="vllm"
if [[ "${WITH_AUDIO}" == "1" ]]; then
    VLLM_SPEC="vllm[audio]"
fi

echo "[3/5] Installing vLLM nightly (${VLLM_SPEC}, ${CUDA_WHEEL_TAG})"
python -m pip install -U --pre "${VLLM_SPEC}" \
    --extra-index-url "https://wheels.vllm.ai/nightly/${CUDA_WHEEL_TAG}" \
    --extra-index-url "https://download.pytorch.org/whl/${CUDA_WHEEL_TAG}" \
    --index-strategy unsafe-best-match

echo "[4/5] Pinning transformers=${PIN_TRANSFORMERS}"
python -m pip install -U "setuptools>=77.0.3,<81" "transformers==${PIN_TRANSFORMERS}"

echo "[5/5] Final package versions"
python -c "import importlib.metadata as m; print('python', __import__('sys').version.split()[0]); print('vllm', m.version('vllm')); print('transformers', m.version('transformers')); print('torch', m.version('torch'))"

echo "Done. Virtualenv: ${VENV_PATH}"
