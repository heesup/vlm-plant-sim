#!/bin/bash
# Script to install PyTorch with CUDA support in digital-crops environment

set -e

echo "=============================================="
echo "Installing PyTorch with CUDA Support"
echo "=============================================="
echo ""

# Load conda module
module load conda

# Check if mamba is available
if command -v mamba &> /dev/null; then
    CONDA_CMD="mamba"
    echo "Using mamba for faster installation"
else
    CONDA_CMD="conda"
    echo "Using conda"
fi

echo ""
echo "Uninstalling existing PyTorch (CPU-only version)..."
$CONDA_CMD run -n digital-crops pip uninstall -y torch torchvision torchaudio || true

echo ""
echo "Cleaning conda cache..."
$CONDA_CMD clean --all -y

echo ""
echo "Installing PyTorch with CUDA 12.1 support..."
echo "This may take several minutes..."
echo ""

# Install PyTorch with CUDA support using pip (more reliable for CUDA versions)
$CONDA_CMD run -n digital-crops pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo ""
echo "Checking installation files..."
$CONDA_CMD run -n digital-crops pip list | grep torch

echo ""
echo "=============================================="
echo "Installation Complete!"
echo "=============================================="
echo ""
echo "Verifying installation..."
$CONDA_CMD run -n digital-crops python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA version: {torch.version.cuda}')
if torch.cuda.is_available():
    print(f'Number of GPUs: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
"

echo ""
echo "You can now submit the GPU test job again:"
echo "  sbatch test_torch_gpu.sh"
