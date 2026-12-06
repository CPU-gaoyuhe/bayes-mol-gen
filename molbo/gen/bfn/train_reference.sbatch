#!/usr/bin/env bash
#SBATCH --job-name=B-ChemBFN-ref
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=B-ChemBFN-ref-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the extracted project}"
source molbo/gen/bfn/activate_bys.sh
export PYTHONPATH="${CHEMBFN_SRC:-$PWD/.envs/ChemBFN}:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
sha256sum --quiet -c configs/B_runtime.sha256
"$PYTHON" -m molbo.contracts
mkdir -p env-records
srun "$PYTHON" -c 'import torch,rdkit; print(torch.__version__, rdkit.__version__, torch.cuda.get_device_name(0))' | tee "env-records/runtime-${SLURM_JOB_ID}.txt"
seed="${SEED:-0}"
epochs="${EPOCHS:-15}"
out="${RESUME_OUT:-pilot/B_bfn_reference_s${seed}_j${SLURM_JOB_ID}}"
if [[ -n "${RESUME_OUT:-}" ]]; then test -s "$out/model.pt"; fi
echo "[TRAIN] recipe=upstream_adapted_v1 epochs=$epochs seed=$seed output=$out"
srun "$PYTHON" -u -m molbo.gen.bfn.train --tokenizer chembfn --device cuda \
  --data data/zinc250k.smi --epochs "$epochs" --batch 128 --seed "$seed" \
  --sample-steps 1000 --samples 100 --out "$out"
"$PYTHON" -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if s["epochs_completed"] == int(sys.argv[2]) and s["valid_rate"] >= 0.8 else 2)' "$out/summary.json" "$epochs"
