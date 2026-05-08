#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# EXPERIMENT 4: Best-Of (Emotion + Coherence balanced)
# R = 0.4*R_emo + 0.4*R_coh + 0.1*R_emp + 0.1*R_len
# ═══════════════════════════════════════════════════════════════════════
#SBATCH --job-name=u23ai055_rlver_best_of
#SBATCH --output=logs/best_of_%j.out
#SBATCH --error=logs/best_of_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=shard:20
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00

set -e
mkdir -p logs outputs/best_of

source activate rlver_multidim 2>/dev/null || conda activate rlver_multidim

echo "=== RLVER Best-Of Training ==="
echo "Reward: R = 0.4*R_emo + 0.4*R_coh + 0.1*R_emp + 0.1*R_len"
echo "Start time: $(date)"
nvidia-smi

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Working directory: $(pwd)"

export PYTHONPATH="$(pwd):$PYTHONPATH"
export HF_HUB_OFFLINE=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export WANDB_PROJECT="rlver_multidim"
export TOKENIZERS_PARALLELISM=false

python -m src.train_grpo --config configs/best_of.yaml

echo "=== Training Done ==="
echo "End time: $(date)"
