#!/usr/bin/env bash
# B=1000 描述性扩展档补录（见 docs/预注册_Amendment_A6_预算1000补录.md）。
#
# 两条路径：
#   * random  —— RNG 状态无法从 metrics 恢复，全量重跑（查表打分，秒级/个）
#   * ei/ucb/vp_ei —— 从已冻结的 b500 run 续跑到 1000（scripts/run_bo.py --resume-from）
#
# 已存在的 qed B=1000 全量 run（tag=m1，27 个）直接复用，不重跑。
# 等价性依据：scripts/verify_b1000_resume.py（qed/seed1001 三方法 max_abs_diff=0）。
#
# 用法：PY=... JOBS=5 bash scripts/run_b1000_backfill.sh
set -u

PY=${PY:-/root/envs/molbo-lead/bin/python}
JOBS=${JOBS:-5}
export OMP_NUM_THREADS=${THREADS:-4}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export NUMEXPR_NUM_THREADS=$OMP_NUM_THREADS

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1
LOG=${LOG:-/tmp/b1000.log}
TAG=${TAG:-b1000}

LAM=$("$PY" -c 'import json;d=json.load(open("configs/vp_ei_lambda.json"));print(d.get("lam", d.get("lambda", d.get("value"))))') || {
  echo "[fail] 读不到 configs/vp_ei_lambda.json" >&2
  exit 1
}

ORACLES="qed drd2 jnk3 gsk3b logp_sa"
SEEDS="1000 1001 1002 1003 1004 1005 1006 1007 1008 1009"

{
  echo "[start] $(date '+%F %T') lam=$LAM jobs=$JOBS threads=$OMP_NUM_THREADS tag=$TAG"
} >> "$LOG"

pool_of() { echo "runs/_pools50k/pool50k_$1.parquet/$1_s0.parquet"; }
have() { [ -f "$1/metrics.parquet" ]; }

n=0
launch() {
  "$@" >> "$LOG" 2>&1 &
  n=$((n + 1))
  if [ "$n" -ge "$JOBS" ]; then
    wait
    n=0
  fi
}

# ---------- 1) random：全量重跑 ----------
n_skip=0
n_launch=0
for o in $ORACLES; do
  for s in $SEEDS; do
    if have "runs/lead_m1_random_${o}_b1000_s${s}" || have "runs/lead_${TAG}_random_${o}_b1000_s${s}"; then
      n_skip=$((n_skip + 1))
      continue
    fi
    launch "$PY" scripts/run_bo.py --method random --oracle "$o" --seed "$s" \
      --budget 1000 --pool "$(pool_of "$o")" --tag "$TAG"
    n_launch=$((n_launch + 1))
  done
done
wait
n=0
echo "[phase1] random 新跑=$n_launch 复用=$n_skip" >> "$LOG"

# ---------- 2) GP：从 b500 续跑 ----------
n_skip=0
n_launch=0
for o in $ORACLES; do
  for m in ei ucb vp_ei; do
    for s in $SEEDS; do
      if have "runs/lead_m1_${m}_${o}_b1000_s${s}" || have "runs/lead_${TAG}_${m}_${o}_b1000_s${s}"; then
        n_skip=$((n_skip + 1))
        continue
      fi
      src="runs/lead_m1_${m}_${o}_b500_s${s}"
      if ! have "$src"; then
        echo "[skip] ${m}/${o}/s${s}: 缺 b500 源 $src" >> "$LOG"
        continue
      fi
      lamarg=()
      [ "$m" = vp_ei ] && lamarg=(--lam "$LAM")
      launch "$PY" scripts/run_bo.py --method "$m" --oracle "$o" --seed "$s" \
        --budget 1000 --pool "$(pool_of "$o")" --tag "$TAG" \
        ${lamarg[@]+"${lamarg[@]}"} --resume-from "$src"
      n_launch=$((n_launch + 1))
    done
  done
done
wait

total=$(ls -d runs/lead_m1_*_b1000_*/metrics.parquet runs/lead_${TAG}_*_b1000_*/metrics.parquet 2>/dev/null | wc -l)
{
  echo "[phase2] GP 新跑=$n_launch 复用=$n_skip"
  echo "[done] $(date '+%F %T') b1000 完成 ${total}/200"
} >> "$LOG"
