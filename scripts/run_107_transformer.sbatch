#!/bin/bash
#SBATCH -J reviewflow-distilbert
#SBATCH -p Students
#SBATCH --qos=qos_stu_default
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/reviewflow-%j.out
#SBATCH -e logs/reviewflow-%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

ROOT="${ROOT:-$HOME/reviewflow}"
cd "$ROOT"
mkdir -p logs results research/reviewflow/exp_v2

module load miniconda/py312
source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | grep -qE '^reviewflow\s'; then
  conda activate reviewflow
elif conda env list | grep -qE '^lagernvs\s'; then
  conda activate lagernvs
else
  conda create -n reviewflow python=3.10 -y
  conda activate reviewflow
fi

python -m pip install -q -U pip
python -m pip install -q "transformers>=4.40,<5" scikit-learn joblib
if ! python -c "import torch" 2>/dev/null; then
  python -m pip install -q torch --index-url https://download.pytorch.org/whl/cu121
fi

echo "HOST=$(hostname) JOB=${SLURM_JOB_ID:-na} DATE=$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

python scripts/train_banking77_transformer.py \
  --data data/external/banking77 \
  --manifest research/reviewflow/banking77_sources.json \
  --epochs 6 \
  --batch-size 32 \
  --learning-rate 5e-5 \
  --max-length 64 \
  --results research/reviewflow/exp_v2/transformer_107.json \
  --out results/transformer_model
