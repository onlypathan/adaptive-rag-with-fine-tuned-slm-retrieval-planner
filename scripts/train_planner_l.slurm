#!/bin/bash
#SBATCH --job-name=planner-test-l
#SBATCH --output=planner_test_l.log
#SBATCH --partition=gpu
##SBATCH --partition=debug
##SBATCH --partition=epyc-64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00


set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p results/planner .hf-cache

if [[ ! -f results/labels/label15301.jsonl || ! -f results/labels/label15301_state.json ]]; then
    echo "Missing the finished label file in results/labels/."
    exit 1
fi
if grep -q "exactly two query dicts" src/planner/planner.py; then
    echo "planner.py still has the discarded stricter split wording."
    exit 1
fi
if ! grep -q "at least two query dicts" src/planner/planner.py; then
    echo "planner.py is missing the original split wording."
    exit 1
fi

module purge
module load gcc/13.3.0
module load python/3.11.9

export HF_HOME="${SLURM_SUBMIT_DIR}/.hf-cache"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_CACHE="${HF_HOME}/hub"
export PYTHONUNBUFFERED=1
export TRAIN_BUDGET_SECONDS=12600

VENV="${SLURM_SUBMIT_DIR}/.venv-carc"
if [[ ! -x "${VENV}/bin/python" ]]; then
    echo "creating virtual environment"
    python3 -m venv "${VENV}"
fi
source "${VENV}/bin/activate"

if ! python -c "import torch, transformers, peft, bitsandbytes" >/dev/null 2>&1; then
    echo "installing Python packages"
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
fi
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "PyPI torch cannot see the GPU. Installing the CUDA 12.6 build of torch==2.14.0."
    python -m pip install --force-reinstall "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
fi
python - << 'PY'
import sys
import torch
print(f"cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("This GPU job loaded a CPU build of PyTorch.")
print(f"gpu: {torch.cuda.get_device_name(0)}")
PY

echo "starting planner QLoRA"
python scripts/train_planner_l.py
echo "job finished"
