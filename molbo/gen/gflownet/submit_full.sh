#!/usr/bin/env bash
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
source molbo/gen/bfn/activate_bys.sh
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PWD/.envs/cache/pip}"
export TMPDIR="${TMPDIR:-$PWD/.envs/tmp}"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" env-records
base_python="$PYTHON"
venv="$PWD/.envs/gfn-tdc041"
if [[ ! -x "$venv/bin/python" ]]; then
    "$base_python" -m venv --system-site-packages "$venv"
fi
py="$venv/bin/python"
export PIP_INDEX_URL=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
echo "[1/3] Installing GFlowNet scoring dependencies"
# PyTDC 0.4.1 declares rdkit-pypi; the base environment already provides RDKit.
# Python 3.11 provides dataclasses. Keep both the base RDKit and CUDA stack.
"$py" -m pip install 'setuptools==80.9.0' 'scikit-learn==1.2.2' \
    'fuzzywuzzy==0.18.0' 'seaborn==0.13.2' 'huggingface-hub==0.25.2' requests 'six==1.17.0'
"$py" -m pip install --no-deps 'PyTDC==0.4.1'

# PyTDC 0.4.1 imports iteritems from an old RDKit compatibility module.
"$py" - <<'PY' | tee env-records/gfn-tdc-compat.txt
import hashlib
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import NamedTemporaryFile
from six import iteritems

dist = distribution("PyTDC")
path = Path(dist.locate_file("tdc/chem_utils/oracle/oracle.py")).resolve()
if dist.version != "0.4.1" or not path.is_relative_to(Path(sys.prefix).resolve()):
    raise RuntimeError("Expected PyTDC 0.4.1 in the dedicated GFlowNet environment")
old = b"from rdkit.six import iteritems"
new = b"from six import iteritems"
data = path.read_bytes()
if data.count(old) == 1 and new not in data:
    data = data.replace(old, new)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)
elif old in data or data.count(new) != 1:
    raise RuntimeError("Unexpected PyTDC oracle source")
print("[OK] PyTDC 0.4.1 uses six.iteritems")
print("patched_source_sha256", hashlib.sha256(path.read_bytes()).hexdigest())
PY

echo "[2/3] Testing both scoring models"
mkdir -p oracle
prepare_oracle() (
    set -e
    name=$1
    file_id=$2
    expected=$3
    file="oracle/${name}_current.pkl"
    part="$file.part"
    upload="${B_UPLOAD_DIR:-$PWD}/${name}_current.pkl"
    url="https://dataverse.harvard.edu/api/access/datafile/$file_id"
    verified() { [[ -f "$1" ]] && printf '%s  %s\n' "$expected" "$1" | md5sum --check --status; }
    if verified "$file"; then
        echo "[OK] $name already verified"
        return
    fi
    if verified "$upload"; then
        cp -- "$upload" "$part"
    else
        if [[ -s "$file" && ! -e "$part" ]]; then mv -- "$file" "$part"; fi
        if ! verified "$part"; then
            echo "[DOWNLOAD] $name"
            if ! curl -fL --retry 3 --connect-timeout 20 -C - -o "$part" "$url"; then
                echo "[ERROR] Transfer interrupted. Re-run to resume, or upload ${name}_current.pkl to ${B_UPLOAD_DIR:-$PWD}/"
                exit 1
            fi
        fi
    fi
    if ! verified "$part"; then
        mv -- "$part" "$part.invalid.$(date +%s)"
        echo "[ERROR] $name checksum mismatch. Re-run for a fresh download or upload the verified file."
        exit 1
    fi
    mv -- "$part" "$file"
    echo "[OK] $name checksum verified"
)
prepare_oracle drd2 6413411 76ea27f466cb3d1b4b451f4c5ab6430e
prepare_oracle jnk3 6413420 d141d58b5ceda75784b14ed28851ae82
export PYTHONPATH="$PWD/molbo/gen/gflownet/vendor/GFNOrg/mols:$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$py" - <<'PY' | tee env-records/gfn-tdc-preflight.txt
import math
from importlib.metadata import version
from rdkit import rdBase
import gflownet
import torch
from tdc import Oracle

print("PyTDC", version("PyTDC"), "scikit-learn", version("scikit-learn"),
      "RDKit", rdBase.rdkitVersion, "torch", torch.__version__)
for name in ("DRD2", "JNK3"):
    oracle = Oracle(name=name)
    smiles = "CCOc1ccccc1"
    # Exercise the evaluator directly too, so the public API's error fallback
    # cannot hide a broken serialized model.
    direct = float(oracle.evaluator_func(smiles))
    value = float(oracle(smiles))
    if not math.isfinite(value) or not 0 <= value <= 1 or not math.isclose(direct, value):
        raise RuntimeError(f"Invalid {name} result: {direct}, {value}")
    print(f"[OK] {name}: {value:.8f}")
PY
"$py" -m pip freeze --all > env-records/gfn-tdc-freeze.txt
sha256sum oracle/drd2_current.pkl oracle/jnk3_current.pkl > env-records/gfn-oracles.sha256

if [[ "${1:-}" == "--preflight-only" ]]; then
    exit 0
fi
echo "[3/3] Submitting six GFlowNet runs"
sbatch <<'SBATCH'
#!/bin/bash
#SBATCH --job-name=B-GFN-full
#SBATCH --partition=gpu_l40,gpu_l48
#SBATCH --array=0-5%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=B-GFN-full-%A_%a.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source molbo/gen/bfn/activate_bys.sh
export PYTHONPATH="$PWD/molbo/gen/gflownet/vendor/GFNOrg/mols:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
py="$PWD/.envs/gfn-tdc041/bin/python"
sha256sum --quiet -c configs/B_runtime.sha256
sha256sum --quiet -c env-records/gfn-oracles.sha256
"$py" -m molbo.contracts
oracles=(drd2 jnk3)
oracle="${oracles[$((SLURM_ARRAY_TASK_ID / 3))]}"
seed=$((1000 + SLURM_ARRAY_TASK_ID % 3))
out="runs/B_gflownet_${oracle}_s${seed}_b1000_j${SLURM_JOB_ID}"
echo "[RUN] oracle=$oracle seed=$seed budget=1000 output=$out"
srun "$py" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
srun "$py" -u -m molbo.gen.gflownet.train --device cuda --seed "$seed" \
  --oracle "$oracle" --budget 1000 --draws 1000 --out "$out"
"$py" -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if s["calls"]==s["budget"]==1000 and s["draws"]==1000 and s["valid_rate"]>=0.5 else 2)' "$out/summary.json"
SBATCH
