#!/bin/bash
#SBATCH -J reviewflow-distilbert
#SBATCH -p Students
#SBATCH --qos=qos_stu_default
#SBATCH --gres=gpu:A100:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

ROOT="${ROOT:-$HOME/reviewflow}"
cd "$ROOT"

module load miniconda/py312
source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | grep -qE '^reviewflow\s'; then
  conda activate reviewflow
elif conda env list | grep -qE '^lagernvs\s'; then
  conda activate lagernvs
else
  conda create -n reviewflow python=3.10 -y
  conda activate reviewflow
  python -m pip install -U pip
  python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
  python -m pip install "transformers>=4.40,<5" numpy scipy scikit-learn joblib
fi

echo "HOST=$(hostname) JOB=${SLURM_JOB_ID:-na} DATE=$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

torchrun --nproc_per_node=4 --master_port=29501 \
  scripts/train_banking77_transformer.py \
  --data data/external/banking77 \
  --manifest research/reviewflow/banking77_sources.json \
  --epochs 6 \
  --batch-size 32 \
  --learning-rate 5e-5 \
  --max-length 64 \
  --results results/transformer_results.json \
  --out results/transformer_model
