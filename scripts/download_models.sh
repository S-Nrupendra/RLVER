#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# Download all models to local cache.
# Run this on a node WITH internet access (login node).
# Compute nodes will load from this cache in offline mode.
# ═══════════════════════════════════════════════════════════════════════

set -e

source activate rlver_multidim 2>/dev/null || conda activate rlver_multidim

# ── Set cache directory ──
# IMPORTANT: Set this to a path accessible by compute nodes
# (e.g., shared filesystem, scratch space)
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
echo "Downloading models to: $HF_HOME"

# ── Download all 3 models ──
python -c "
import os
os.environ['HF_HOME'] = os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface'))

from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import AutoModelForSequenceClassification

# 1. Agent model — Qwen2.5-1.5B-Instruct (~3GB)
print('='*50)
print('Downloading Qwen2.5-1.5B-Instruct...')
AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct', trust_remote_code=True)
AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct', trust_remote_code=True)
print('  ✓ Done')

# 2. SAGE simulator — Qwen2.5-7B-Instruct (~15GB, will be loaded in 4-bit ~4GB)
print('='*50)
print('Downloading Qwen2.5-7B-Instruct...')
AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct', trust_remote_code=True)
AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-7B-Instruct', trust_remote_code=True)
print('  ✓ Done')

# 3. Multilingual NLI model for coherence — mDeBERTa + XNLI (~560MB)
#    Trained on XNLI (15 languages including Chinese) + 2.7M multilingual pairs
print('='*50)
print('Downloading multilingual NLI model (Chinese-capable)...')
AutoTokenizer.from_pretrained('MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7')
AutoModelForSequenceClassification.from_pretrained('MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7')
print('  ✓ Done')

# 4. Chinese sentiment model for empathy scoring (~440MB)
#    Chinese RoBERTa fine-tuned on 8 Chinese sentiment datasets (227K samples)
print('='*50)
print('Downloading Chinese sentiment model...')
AutoTokenizer.from_pretrained('IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment')
AutoModelForSequenceClassification.from_pretrained('IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment', use_safetensors=True)
print('  ✓ Done')

# 5. EmpatheticDialogues test set for evaluation
#    Manual step: download from https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz
#    Extract test.csv and place at data/empathetic_dialogues_test.csv
print('='*50)
import os
ed_path = os.path.join('data', 'empathetic_dialogues_test.csv')
if os.path.exists(ed_path):
    print(f'EmpatheticDialogues test set found at {ed_path} ✓')
else:
    print(f'EmpatheticDialogues test set NOT found at {ed_path}')
    print('  To set up:')
    print('  1. Download: https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz')
    print('  2. Extract test.csv and place at data/empathetic_dialogues_test.csv')
    print('  (SAGE evaluation will still work without this)')

print('='*50)
print('All models and datasets downloaded successfully!')
print(f'Cache location: {os.environ[\"HF_HOME\"]}')
"

echo ""
echo "=== Models downloaded! ==="
echo "Cache at: $HF_HOME"
echo ""
echo "Next steps:"
echo "  1. sbatch scripts/generate_openings.sh"
echo "  2. sbatch scripts/run_baseline.sh"
echo ""
echo "NOTE: On compute nodes, set HF_HUB_OFFLINE=1 to avoid internet access."
echo "The SLURM scripts already handle this."