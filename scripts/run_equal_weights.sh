#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# EXPERIMENT 2: Equal Weights
# R = 0.25*R_emo + 0.25*R_coh + 0.25*R_emp + 0.25*R_len
# ═══════════════════════════════════════════════════════════════════════
#SBATCH --job-name=u23ai055_rlver_equal
#SBATCH --output=logs/equal_%j.out
#SBATCH --error=logs/equal_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=shard:20
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00

set -e
mkdir -p logs outputs/equal_weights

source activate rlver_multidim 2>/dev/null || conda activate rlver_multidim

echo "=== RLVER Equal Weights Training ==="
echo "Reward: R = 0.25*R_emo + 0.25*R_coh + 0.25*R_emp + 0.25*R_len"
echo "Start time: $(date)"
nvidia-smi

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Working directory: $(pwd)"

export PYTHONPATH="$(pwd):$PYTHONPATH"
export HF_HUB_OFFLINE=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export WANDB_PROJECT="rlver_multidim"
export TOKENIZERS_PARALLELISM=false

python -m src.train_grpo --config configs/equal_weights.yaml

echo "=== Training Done ==="
echo "End time: $(date)"
