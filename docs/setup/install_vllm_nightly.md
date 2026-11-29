# Install vLLM Nightly with uv

Use this on farm:

```bash
rm -rf ~/.venv-vllm-nightly
export PATH="$HOME/.local/bin:$PATH"

uv venv --python 3.12 ~/.venv-vllm-nightly
source ~/.venv-vllm-nightly/bin/activate

uv pip install -U vllm --pre \
  --extra-index-url https://wheels.vllm.ai/nightly/cu124 \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match

uv pip install transformers==5.5.0
```

# Fix nvJitLink CUDA symbol error

If you see:
`undefined symbol: __nvJitLinkGetErrorLogSize_12_9`

prefer venv-bundled NVIDIA libs before system CUDA:

```bash
VENV_SITE_PKGS=$(python -c "import site; print(site.getsitepackages()[0])")
NVIDIA_LIB_PATH=$(find "$VENV_SITE_PKGS/nvidia" -maxdepth 3 -type d -name lib | tr '\n' ':' | sed 's/:$//')
export LD_LIBRARY_PATH="$NVIDIA_LIB_PATH:${LD_LIBRARY_PATH:-}"
```

# Verify

```bash
python -c "import importlib.metadata as m; print('vllm', m.version('vllm')); print('transformers', m.version('transformers')); print('torch', m.version('torch'))"
python -c "import torch; print('cuda_available', torch.cuda.is_available())"
```