#!/usr/bin/env bash
#SBATCH --job-name=B-ChemBFN
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=B-ChemBFN-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the extracted bundle directory}"
export PYTHONPATH="${CHEMBFN_SRC:-$PWD/.envs/ChemBFN}:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
source molbo/gen/bfn/activate_bys.sh
mkdir -p env-records
srun "$PYTHON" -c 'import sys,torch,rdkit; print(sys.executable,torch.__version__,rdkit.__version__,torch.version.cuda,torch.cuda.get_device_name(0))' | tee "env-records/runtime-${SLURM_JOB_ID}.txt"
sha256sum -c configs/B_runtime.sha256 --quiet
"$PYTHON" -m molbo.contracts
seed="${SEED:-0}"
steps="${STEPS:-7500}"
tokenizer="${TOKENIZER:-smiles}"
out="pilot/B_bfn_${tokenizer}_s${seed}_j${SLURM_JOB_ID}"
if [[ -n "${RESUME_OUT:-}" ]]; then
    test -s "$RESUME_OUT/model.pt"
    out="$RESUME_OUT"
fi
echo "[TRAIN] ChemBFN tokenizer=$tokenizer target_steps=$steps"
srun "$PYTHON" -u -m molbo.gen.bfn.train --data data/zinc250k.smi --device cuda \
    --seed "$seed" --steps "$steps" --tokenizer "$tokenizer" --batch "${BATCH:-32}" --samples 100 --out "$out"
"$PYTHON" -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if s["steps"]==int(sys.argv[2]) and s["valid_rate"]>=0.8 else 2)' "$out/summary.json" "$steps"
