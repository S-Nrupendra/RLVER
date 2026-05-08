#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# Generate opening messages for all training profiles.
# Must be run ONCE before training experiments.
# ═══════════════════════════════════════════════════════════════════════
#SBATCH --job-name=u23ai055_rlver_openings
#SBATCH --output=logs/openings_%j.out
#SBATCH --error=logs/openings_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=shard:H100:16
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00

set -e
mkdir -p logs data

# Activate environment
source activate rlver_multidim 2>/dev/null || conda activate rlver_multidim

export HF_HUB_OFFLINE=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

echo "=== Generating opening messages ==="
echo "Start time: $(date)"

# cd into project root (sbatch was run from rlver_multidim/)
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Working directory: $(pwd)"

# Ensure src is on PYTHONPATH
export PYTHONPATH="$(pwd):$PYTHONPATH"

python -m src.train_grpo \
    --config configs/baseline.yaml \
    --generate_openings

echo "=== Done ==="
echo "End time: $(date)"
echo "Openings saved to data/train_openings.jsonl"
