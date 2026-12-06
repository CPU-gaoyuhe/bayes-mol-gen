#!/usr/bin/env bash
# 主矩阵：5 oracle x 10 官方 seed x 4 方法
#
# 每个 (method, oracle, seed) 只跑 B=1000 一次，其余五档由 scripts/run_matrix.py
# 的前缀截断派生（合法性见该脚本头部说明 + `run_matrix.py verify` 实测）。
#
# 并发：默认 5。单进程常驻约 1.2 GB（50k x 2048 float32 指纹 410 MB + uint8 102 MB
# + sklearn/rdkit），5 并发约 6 GB，机器 15 GB，留余量给 VAE 训练。
#
# 用法：
#   bash scripts/run_all.sh              # 全量
#   bash scripts/run_all.sh drd2         # 只跑某个 oracle
#   JOBS=4 bash scripts/run_all.sh       # 改并发
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/root/envs/molbo-lead/bin/python}
JOBS=${JOBS:-5}
MAXB=${MAXB:-500}
BUDGETS=${BUDGETS:-"20 50 100 200 500"}
# 线程限流：5 并发时每进程 4 线程。实测默认线程 49/进程 → load 74（20 核超订），
# 单 run 墙钟 1.5 h（B=1000）；降档到 B=500 后 max-budget 由 MAXB 控制。
export OMP_NUM_THREADS=${THREADS:-4} OPENBLAS_NUM_THREADS=${THREADS:-4}
export MKL_NUM_THREADS=${THREADS:-4} NUMEXPR_NUM_THREADS=${THREADS:-4}
LAM=$(/root/envs/molbo-lead/bin/python -c 'import json;print(json.load(open("configs/vp_ei_lambda.json"))["lam"])' 2>/dev/null || echo 0.5)
echo "[cfg] lam=$LAM jobs=$JOBS py=$PY"

ORACLES=${1:-"qed drd2 jnk3 gsk3b logp_sa"}
LIST=()
for o in $ORACLES; do
  for s in $(seq 1000 1009); do
    for m in random ei ucb vp_ei; do
      LIST+=("$m" "$o" "$s")
    done
  done
done
echo "[plan] ${#LIST[@]} 个数 / 3 = $(( ${#LIST[@]} / 3 )) 个 run"

run_one() {
  local m=$1 o=$2 s=$3
  local extra=""
  [ "$m" = "vp_ei" ] && extra="--lam $LAM"
  $PY scripts/run_matrix.py run \
      --method "$m" --oracle "$o" --seed "$s" \
      --pool "runs/_pools50k/pool50k_$o.parquet/${o}_s0.parquet" \
      --max-budget "$MAXB" --budgets $BUDGETS --tag m1 $extra 2>&1 \
    | tr -d '\000' | grep -avE "^w s l" | grep -aE "^\[|wall=|best=" | sed "s|^|[$m/$o/s$s] |"
}
export -f run_one
export PY LAM MAXB BUDGETS

printf '%s\n' "${LIST[@]}" | xargs -n 3 -P "$JOBS" bash -c 'run_one "$@"' _
echo "[done] 主矩阵结束 $(date -Is)"
