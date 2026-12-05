#!/usr/bin/env bash
# 主矩阵全自动流水线：等池 -> 验嵌套 -> 选 λ -> 跑矩阵
#
# 每一阶段失败即整体停止（不许跳过验证直接烧 100 小时算力）。
# 全部阶段可重入：run_matrix.py 见到已完成的父 run 会 skip 并只补派生。
#
# 用法： bash scripts/run_pipeline.sh
# 日志： .agents/logs/pipeline_<时间>.log
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
PY=/root/envs/molbo-lead/bin/python
LOG_DIR=.agents/logs
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/pipeline_$(date +%Y%m%d_%H%M%S).log"
STEP=".agents/logs/_step"
: > "$STEP"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { say "FATAL: $*"; exit 1; }

# ---------- 1. 等五个 50k 池 ----------
say "阶段 1/5：等待 50k 池"
for i in $(seq 1 120); do
  n=0
  for o in qed drd2 jnk3 gsk3b logp_sa; do
    [ -f "runs/_pools50k/pool50k_$o.parquet/${o}_s0.parquet" ] && n=$((n+1))
  done
  [ "$n" -eq 5 ] && break
  sleep 20
done
[ "$n" -eq 5 ] || die "超时：只见到 $n/5 个池"
say "五个池齐了"

# 池完整性：n_valid 必须 50000，且跨 oracle 分子集必须逐位相同（配对前提）
$PY - <<'EOF' 2>&1 | tr -d '\000' | tee -a "$LOG"
import json, pandas as pd
ref = None
for o in ("qed","drd2","jnk3","gsk3b","logp_sa"):
    d = f"runs/_pools50k/pool50k_{o}.parquet"
    m = json.load(open(f"{d}/{o}_s0.manifest.json", encoding="utf-8"))
    df = pd.read_parquet(f"{d}/{o}_s0.parquet")
    assert m["n_valid"] == 50000, (o, m["n_valid"])
    smi = df["smiles"].tolist()
    if ref is None:
        ref = smi
        print(f"  [ref] {o} n={len(smi)}")
    else:
        assert smi == ref, f"{o} 分子集与 qed 不一致 -> 跨 oracle 配对不成立"
        print(f"  [ok ] {o} n={len(smi)} 分子集与 qed 逐位一致")
print("  [PASS] 五池分子集共用，pool_sha256 各不同（分数不同）")
EOF
[ "${PIPESTATUS[0]}" = "0" ] || die "池完整性检查失败"

# ---------- 2. 嵌套截断实测校验 ----------
say "阶段 2/5：验证 B=1000 的前 100 步 == 独立 B=100"
if $PY scripts/run_matrix.py verify --method ei --oracle drd2 --seed 0 \
      --pool runs/_pools/drd2_s0.parquet 2>&1 | tr -d '\000' | tee -a "$LOG" | grep -q "verdict=PASS"; then
  say "嵌套 PASS"
else
  die "嵌套校验 FAIL —— 前缀截断非法，必须改为每个预算单独跑"
fi

# ---------- 3. λ 选择（JNK3, 预跑 seed 0-4） ----------
say "阶段 3/5：VP-EI 的 λ 选择"
POOL_J=runs/_pools50k/pool50k_jnk3.parquet/jnk3_s0.parquet
tune_one() {
  local tag=$1 m=$2 s=$3 extra=$4
  $PY scripts/run_matrix.py run --method "$m" --oracle jnk3 --seed "$s" \
      --pool "$POOL_J" --max-budget 500 --tag "$tag" --budgets 100 500 $extra 2>&1 \
    | tr -d '\000' | grep -aE "^\[" | sed "s|^|[$tag/s$s] |"
}
export -f tune_one; export PY POOL_J
for s in 0 1 2 3 4; do echo "lam000 ei $s ---"; done > "$LOG_DIR/.tune.list"
printf '%s\n' "lam010 vp_ei 0 --lam 0.1" "lam010 vp_ei 1 --lam 0.1" "lam010 vp_ei 2 --lam 0.1" \
  "lam010 vp_ei 3 --lam 0.1" "lam010 vp_ei 4 --lam 0.1" \
  "lam050 vp_ei 0 --lam 0.5" "lam050 vp_ei 1 --lam 0.5" "lam050 vp_ei 2 --lam 0.5" \
  "lam050 vp_ei 3 --lam 0.5" "lam050 vp_ei 4 --lam 0.5" \
  "lam100 vp_ei 0 --lam 1.0" "lam100 vp_ei 1 --lam 1.0" "lam100 vp_ei 2 --lam 1.0" \
  "lam100 vp_ei 3 --lam 1.0" "lam100 vp_ei 4 --lam 1.0" \
  "lam000 ei 0 " "lam000 ei 1 " "lam000 ei 2 " "lam000 ei 3 " "lam000 ei 4 " \
  | xargs -d '\n' -P 5 -I{} bash -c 'read -r t m s e <<< "{}"; tune_one "$t" "$m" "$s" "$e"' 2>&1 | tee -a "$LOG"

$PY scripts/select_lambda.py 2>&1 | tee -a "$LOG" || die "λ 选择失败"
[ -f configs/vp_ei_lambda.json ] || die "configs/vp_ei_lambda.json 未生成"

# ---------- 4. 主矩阵 ----------
say "阶段 4/5：主矩阵 5 oracle x 10 seed x 4 方法（B=1000 嵌套派生六档）"
JOBS=5 bash scripts/run_all.sh 2>&1 | tee -a "$LOG" || die "主矩阵有 run 失败"

# ---------- 5. 收口 ----------
say "阶段 5/5：清点"
$PY - <<'EOF' 2>&1 | tee -a "$LOG"
import glob, json, collections
cnt = collections.Counter(); bad = []
for d in sorted(glob.glob("runs/lead_m1_*")):
    try:
        m = json.load(open(d + "/manifest.json", encoding="utf-8"))
    except Exception as e:
        bad.append((d, str(e))); continue
    if m.get("status") != "ok":
        bad.append((d, m.get("status"))); continue
    cnt[(m["method"], int(m["budget"]))] += 1
print("  期望：每 (method, budget) 恰 50 个（5 oracle x 10 seed）")
for k in sorted(cnt):
    flag = "" if cnt[k] == 50 else "  <<< 数量不对"
    print(f"  {k[0]:>7} b{k[1]:<5} {cnt[k]:>3}{flag}")
print(f"  失败/异常 run: {len(bad)}")
for b in bad[:10]:
    print("   ", b)
EOF
say "全部完成"
