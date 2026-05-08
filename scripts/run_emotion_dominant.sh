#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# EXPERIMENT 3: Emotion-Dominant
# R = 0.5*R_emo + 0.2*R_coh + 0.2*R_emp + 0.1*R_len
# ═══════════════════════════════════════════════════════════════════════
#SBATCH --job-name=u23ai055_rlver_emo_dom
#SBATCH --output=logs/emotion_dom_%j.out
#SBATCH --error=logs/emotion_dom_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=shard:15
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00

set -e
mkdir -p logs outputs/emotion_dominant

source activate rlver_multidim 2>/dev/null || conda activate rlver_multidim

echo "=== RLVER Emotion-Dominant Training ==="
echo "Reward: R = 0.5*R_emo + 0.2*R_coh + 0.2*R_emp + 0.1*R_len"
echo "Start time: $(date)"
nvidia-smi

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Working directory: $(pwd)"

export PYTHONPATH="$(pwd):$PYTHONPATH"
export HF_HUB_OFFLINE=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export WANDB_PROJECT="rlver_multidim"
export TOKENIZERS_PARALLELISM=false

python -m src.train_grpo --config configs/emotion_dominant.yaml

echo "=== Training Done ==="
echo "End time: $(date)"
