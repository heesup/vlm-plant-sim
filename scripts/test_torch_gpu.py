#!/usr/bin/env python3
"""
PyTorch GPU Test Script
Tests CUDA availability and basic GPU operations
"""

import torch
import sys

def main():
    print("=" * 60)
    print("PyTorch GPU Test")
    print("=" * 60)
    
    # Check PyTorch version
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"PyTorch CUDA built version: {torch.version.cuda if torch.version.cuda else 'None (CPU-only build)'}")
    
    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if not cuda_available:
        print("\n❌ CUDA is NOT available. PyTorch cannot use GPU.")
        print("\nPossible reasons:")
        print("1. PyTorch was installed without CUDA support (CPU-only version)")
        print("2. CUDA drivers are not properly installed on the system")
        print("3. GPU is not accessible to this process")
        
        print("\nTo install PyTorch with CUDA support, run:")
        print("  mamba install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia")
        print("  or")
        print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        
        print("\nTo check system CUDA installation:")
        print("  nvidia-smi")
        print("  nvcc --version")
        sys.exit(1)
    
    # CUDA version
    print(f"CUDA version: {torch.version.cuda}")
    
    # Number of GPUs
    num_gpus = torch.cuda.device_count()
    print(f"Number of GPUs: {num_gpus}")
    
    # List all GPUs
    print("\n" + "-" * 60)
    print("GPU Details:")
    print("-" * 60)
    for i in range(num_gpus):
        print(f"\nGPU {i}:")
        print(f"  Name: {torch.cuda.get_device_name(i)}")
        print(f"  Compute Capability: {torch.cuda.get_device_capability(i)}")
        
        # Memory info
        mem_total = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        mem_allocated = torch.cuda.memory_allocated(i) / (1024**3)
        mem_reserved = torch.cuda.memory_reserved(i) / (1024**3)
        
        print(f"  Total Memory: {mem_total:.2f} GB")
        print(f"  Allocated Memory: {mem_allocated:.2f} GB")
        print(f"  Reserved Memory: {mem_reserved:.2f} GB")
    
    # Test GPU computation
    print("\n" + "-" * 60)
    print("Testing GPU Computation:")
    print("-" * 60)
    
    device = torch.device("cuda:0")
    print(f"\nUsing device: {device}")
    
    # Create tensors on GPU
    print("\n1. Creating random tensors on GPU...")
    size = 5000
    x = torch.randn(size, size, device=device)
    y = torch.randn(size, size, device=device)
    
    print(f"   Tensor shape: {x.shape}")
    print(f"   Tensor device: {x.device}")
    print(f"   Tensor dtype: {x.dtype}")
    
    # Perform matrix multiplication
    print("\n2. Performing matrix multiplication...")
    import time
    start = time.time()
    z = torch.matmul(x, y)
    torch.cuda.synchronize()  # Wait for GPU to finish
    elapsed = time.time() - start
    
    print(f"   Result shape: {z.shape}")
    print(f"   Time elapsed: {elapsed:.4f} seconds")
    print(f"   Operations: {size}x{size} @ {size}x{size}")
    
    # Check result
    print(f"\n3. Verifying result...")
    print(f"   Sum of result: {z.sum().item():.2f}")
    print(f"   Mean of result: {z.mean().item():.6f}")
    
    # Memory usage after computation
    mem_allocated_after = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"\n4. Memory after computation: {mem_allocated_after:.2f} GB")
    
    # Clean up
    del x, y, z
    torch.cuda.empty_cache()
    
    print("\n" + "=" * 60)
    print("✅ GPU test completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
