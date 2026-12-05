#!/usr/bin/env bash
# λ 扫描第二轮（惩罚尺度修正后）。背景：第一轮 α = EI − λ·σ̂ 中 σ̂ 被单位化到
# 量级 ~1，而 JNK3 的 EI 量级 ~1e-3，λ=0.1 时惩罚即吞掉 EI，导致 λ=0.1/0.5/1.0
# 三档逐位同解（见 configs/vp_ei_lambda_rerun_trigger.json 与决策文档）。
# 修正后 α = EI − λ·σ̂·std(EI)，λ 为"惩罚强度占本步 EI 波动的比例"。
#
# 本脚本只重跑 λ>0 的三档：λ=0 的 VPEI 仍逐位返回 EI，故 lam000 那 10 个 run
# （method=ei，代码未变）继续有效，不重跑。
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=/root/envs/molbo-lead/bin/python
POOL="$ROOT/runs/_pools50k/pool50k_jnk3.parquet/jnk3_s0.parquet"
LOG=/tmp/lam2.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "lam2 (scale-fixed) start pid=$$"
[ -f "$POOL" ] || { say "missing jnk3 pool: $POOL"; exit 1; }

# 每档 5 seed 并发（实测 5 × ~1.8GB ≈ 9GB < 15GB；不要加大，会 OOM）
for spec in "010 0.1" "050 0.5" "100 1.0"; do
  TAG=$(echo "$spec" | cut -d' ' -f1)
  LAM=$(echo "$spec" | cut -d' ' -f2)
  say "tier lam${TAG} (lam=${LAM}) start"
  for s in 0 1 2 3 4; do
    "$PY" scripts/run_matrix.py run --method vp_ei --oracle jnk3 --seed "$s" \
        --pool "$POOL" --max-budget 500 --tag "lam${TAG}" --budgets 100 500 --lam "$LAM" \
        >>"$LOG" 2>&1 &
  done
  wait
  n=$(find runs -path "*lam${TAG}*" -name metrics.parquet | wc -l)
  say "tier lam${TAG} done, metrics=${n}/10"
  if [ "$n" -lt 10 ]; then say "WARN tier lam${TAG} incomplete"; fi
done

say "select lambda"
"$PY" scripts/select_lambda.py >>"$LOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then say "FATAL: select_lambda failed rc=$rc"; exit 1; fi
say "select_lambda ok -> configs/vp_ei_lambda.json"
awk '/"lam":/ {print "selected " $0; exit}' configs/vp_ei_lambda.json | tee -a "$LOG"
