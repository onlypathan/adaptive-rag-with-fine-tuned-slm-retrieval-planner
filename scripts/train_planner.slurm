#!/bin/bash
#SBATCH --job-name=planner-test
#SBATCH --output=planner_test.log
#SBATCH --partition=gpu
##SBATCH --partition=debug
##SBATCH --partition=epyc-64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00



set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

module purge
module load gcc/13.3.0
module load python/3.11.9

export HF_HOME="$PWD/.hf-cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_CACHE="$HF_HOME/hub"
export PYTHONUNBUFFERED=1

mkdir -p "$HF_HOME" results/planner

# Create Python environment if needed
VENV="$PWD/.venv-carc"

if [[ ! -x "$VENV/bin/python" ]]; then
    python3 -m venv "$VENV"
fi

source "$VENV/bin/activate"

# Install dependencies if missing
if ! python -c "import torch, transformers, peft, bitsandbytes" >/dev/null 2>&1; then
    python -m pip install -r requirements.txt
fi

# Verify GPU
python - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU unavailable")
print("GPU:", torch.cuda.get_device_name(0))
PY

# Run short QLoRA training test
echo "Starting planner smoke test"

python scripts/train_planner.py --smoke --allow-local

echo "Smoke test completed successfully"
