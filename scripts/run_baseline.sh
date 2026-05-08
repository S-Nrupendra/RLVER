#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# EXPERIMENT 1: Baseline — Scalar Emotion Reward Only
# R = 1.0 * R_emotion  (original RLVER setup)
# ═══════════════════════════════════════════════════════════════════════
#SBATCH --job-name=u23ai055_rlver_baseline
#SBATCH --output=logs/baseline_%j.out
#SBATCH --error=logs/baseline_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=shard:15
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00

set -e
mkdir -p logs outputs/baseline

source activate rlver_multidim 2>/dev/null || conda activate rlver_multidim

echo "=== RLVER Baseline Training ==="
echo "Reward: R = 1.0 * R_emotion"
echo "Start time: $(date)"
nvidia-smi

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Working directory: $(pwd)"

export PYTHONPATH="$(pwd):$PYTHONPATH"
export HF_HUB_OFFLINE=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export WANDB_PROJECT="rlver_multidim"
export TOKENIZERS_PARALLELISM=false

python -m src.train_grpo --config configs/baseline.yaml

echo "=== Training Done ==="
echo "End time: $(date)"
