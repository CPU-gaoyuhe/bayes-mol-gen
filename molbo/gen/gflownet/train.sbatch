#!/usr/bin/env bash
#SBATCH --job-name=B-GFlowNet
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=B-GFlowNet-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the extracted bundle directory}"
export PYTHONPATH="$PWD/molbo/gen/gflownet/vendor/GFNOrg/mols:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
source molbo/gen/bfn/activate_bys.sh
mkdir -p env-records
srun "$PYTHON" -c 'import sys,torch,rdkit; print(sys.executable,torch.__version__,rdkit.__version__,torch.version.cuda,torch.cuda.get_device_name(0))' | tee "env-records/runtime-${SLURM_JOB_ID}.txt"
sha256sum -c configs/B_runtime.sha256 --quiet
"$PYTHON" -m molbo.contracts
seed="${SEED:-0}"
oracle="${ORACLE:-qed}"
budget="${BUDGET:-100}"
out="pilot/B_gflownet_${oracle}_s${seed}_b${budget}_j${SLURM_JOB_ID}"
srun "$PYTHON" -u -m molbo.gen.gflownet.train --device cuda --seed "$seed" \
    --oracle "$oracle" --budget "$budget" --draws 1000 --out "$out"
"$PYTHON" -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if s["draws"]==1000 and s["valid_rate"]>=0.5 else 2)' "$out/summary.json"
