#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# Environment Setup Script for HPC
# Run this ONCE on a login node (with internet access) before any jobs.
# ═══════════════════════════════════════════════════════════════════════

set -e

echo "=== RLVER Multi-Dim: Environment Setup ==="

# ── Set model cache directory (change to your HPC scratch/shared storage) ──
# This ensures models are downloaded to a known location accessible by
# compute nodes (which often have no internet).
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
echo "Model cache dir: $HF_HOME"

# ── Create conda environment ──
conda create -n rlver_multidim python=3.10 -y
source activate rlver_multidim 2>/dev/null || conda activate rlver_multidim

# ── Install PyTorch (adjust CUDA version for your HPC) ──
# Check your CUDA version with: nvidia-smi
#   CUDA 11.8: pip install torch --index-url https://download.pytorch.org/whl/cu118
#   CUDA 12.1: pip install torch --index-url https://download.pytorch.org/whl/cu121
#   CUDA 12.4: pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install torch --index-url https://download.pytorch.org/whl/cu121

# ── Install project dependencies ──
pip install -r requirements.txt

echo ""
echo "=== Environment setup complete! ==="
echo "Now run model downloads: bash scripts/download_models.sh"
