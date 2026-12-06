#!/usr/bin/env bash
# PPO 全量实验网格（420 run = 4 PPO 配置 × 3 oracle × 10 seed × 2 预算 + 3 σ 基线）
#
# 退出码约定（2026-12-06 修复）：
#   旧版把 Python 的输出管道给 grep/tee，脚本退出码变成 grep 的 0，
#   于是**子任务失败也会照常打印 ALL DONE**。现在显式检查每个子任务的退出码，
#   任一失败即整体失败；结束前还会跑一次 420 条完整性检查。
set -u
cd "$(dirname "$0")/../../.." || exit 1
PY=.venv/Scripts/python.exe
LOG=runs_online/_full_grid.log
mkdir -p runs_online
: > "$LOG"
FAILED=0

run() {
  echo "=== $* ===" | tee -a "$LOG"
  # 取 **Python 自己**的退出码（PIPESTATUS[0]）。
  # 不能用 `set -o pipefail; ... | grep ...; rc=$?`：那样 rc 是「最后一个非零」，
  # 而 grep 在没匹配到行时返回 1，会把成功的子任务误判成失败（反之亦然）。
  "$PY" -m molbo.baselines.ppo.run_ppo_matrix "$@" 2>&1 \
    | grep -E "^完成|失败|拒绝|错误" | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "[FAIL] $* (rc=$rc)" | tee -a "$LOG"
    FAILED=1
  fi
}

for lr in 3e-4 3e-2 1e-1; do
  run --stage full --lr "$lr"
done

run --stage full --lr 1e-1 --entropy-coef 0

for sd in 1.0 1.6 2.0; do
  run --stage full --policy random --rand-std "$sd"
done

if [ "$FAILED" -ne 0 ]; then
  echo "=== 有子任务失败，不打印 ALL DONE ===" | tee -a "$LOG"
  exit 1
fi

# 结束前跑一次完整性检查（配置数=7、种子恰好 1000-1009、轨迹非空）
if ! "$PY" -m molbo.baselines.ppo.common_budget > /dev/null 2>&1; then
  echo "=== 完整性检查未通过，不打印 ALL DONE ===" | tee -a "$LOG"
  exit 1
fi

echo "=== ALL DONE ===" | tee -a "$LOG"
