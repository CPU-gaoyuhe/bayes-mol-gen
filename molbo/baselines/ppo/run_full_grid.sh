#!/usr/bin/env bash
# PPO 全量实验网格（本地跑的编排脚本，不进仓库）
# 420 run = PPO(3 lr × 3 oracle) 180 + PPO(熵关) 60 + Random(3 σ × 3 oracle) 180
set -u
cd "$(dirname "$0")/../../.." || exit 1
PY=.venv/Scripts/python.exe
LOG=runs_online/_full_grid.log
mkdir -p runs_online
: > "$LOG"

run() {
  echo "=== $* ===" | tee -a "$LOG"
  "$PY" -m molbo.baselines.ppo.run_ppo_matrix "$@" 2>&1 | grep -E "^完成|失败|拒绝" | tee -a "$LOG"
}

for lr in 3e-4 3e-2 1e-1; do
  run --stage full --lr "$lr"
done

run --stage full --lr 1e-1 --entropy-coef 0

for sd in 1.0 1.6 2.0; do
  run --stage full --policy random --rand-std "$sd"
done

echo "=== ALL DONE ===" | tee -a "$LOG"
