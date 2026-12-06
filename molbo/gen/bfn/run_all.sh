#!/usr/bin/env bash
# Replay the measured comparison from the archived, unlabelled candidate pools.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
cd "$root"
out="${B_RUN_DIR:-$root/runs/B_chembfn_bo}"
export PYTHONPATH="${CHEMBFN_SRC:-$root/.envs/ChemBFN}:$root${PYTHONPATH:+:$PYTHONPATH}"
oracle_dir="${ORACLE_DIR:-$root/oracle}"
score_python="${BO_PYTHON:-python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" == "--generate" ]]; then
    "${GEN_PYTHON:-python}" "$here/generate_pool.py" --out "$out" \
        --seeds 1000 1001 1002 --draws 1536 --steps 100 --batch 32 \
        --device cuda --matmul-precision high
fi
"$score_python" "$here/compare.py" --out "$out" --oracle-dir "$oracle_dir" \
    --seeds 1000 1001 1002 --initial 10 --budgets 20 50 100 200 500 1000
"${PLOT_PYTHON:-$score_python}" "$here/report.py" "$out"
