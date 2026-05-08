#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# Evaluate all trained checkpoints
# Runs SAGE multi-turn and EmpatheticDialogues benchmark
# ═══════════════════════════════════════════════════════════════════════
#SBATCH --job-name=u23ai055_rlver_eval
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=shard:H100:35
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00

set -e
mkdir -p logs

source activate rlver_multidim 2>/dev/null || conda activate rlver_multidim

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Working directory: $(pwd)"

export PYTHONPATH="$(pwd):$PYTHONPATH"
export HF_HUB_OFFLINE=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

EXPERIMENTS=("baseline" "equal_weights" "emotion_dominant" "best_of")
CONFIGS=("baseline" "equal_weights" "emotion_dominant" "best_of")

echo "=== RLVER Evaluation ==="
echo "Start time: $(date)"

# Also evaluate the base model (no training) as reference
echo "--- Evaluating base model (no training) ---"
python -m src.evaluate \
    --config configs/baseline.yaml \
    --checkpoint "" \
    --output_dir eval_results/base_model \
    --eval_all \
    --max_test_profiles 50 \
    --max_turns 5

# Evaluate each trained model
for i in "${!EXPERIMENTS[@]}"; do
    exp="${EXPERIMENTS[$i]}"
    cfg="${CONFIGS[$i]}"
    checkpoint="outputs/${exp}/final_model"

    if [ ! -d "$checkpoint" ]; then
        echo "WARNING: Checkpoint not found: $checkpoint — skipping"
        continue
    fi

    echo "--- Evaluating: ${exp} ---"
    python -m src.evaluate \
        --config "configs/${cfg}.yaml" \
        --checkpoint "$checkpoint" \
        --output_dir "eval_results/${exp}" \
        --eval_all \
        --max_test_profiles 50 \
        --max_turns 5
done

echo "=== All evaluations complete ==="
echo "End time: $(date)"

# ── Print summary comparison ──
echo ""
echo "=== RESULTS SUMMARY ==="
for exp in "base_model" "${EXPERIMENTS[@]}"; do
    summary="eval_results/${exp}/summary.json"
    if [ -f "$summary" ]; then
        echo "--- ${exp} ---"
        cat "$summary"
        echo ""
    fi
done
