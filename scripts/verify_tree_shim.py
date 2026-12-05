#!/usr/bin/env python
"""证明 sklearn shim 不改变任何分数（"不带来额外变数"的证据）。

三项检查：
A. DRD2 不受影响：用现有池 parquet 里的分子重打分，与原分数**逐位相同**。
B. JNK3 / GSK3B：把补的那一列从 0 全改成 1，预测仍须**逐位相同**
   → 证明 ``missing_go_to_left`` 在我们的输入上根本没被读取。
C. 记录 shim 状态与环境版本，供正文引用。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

TMP = os.path.join(ROOT, ".agents")
os.makedirs(TMP, exist_ok=True)
PROBE_N = 64
POOL = "runs/_pools/drd2_s0.parquet"
LOG = []
WANT = [a for a in sys.argv[1:] if a and not a.startswith("-")] or ["jnk3", "gsk3b"]


def log(line: str) -> None:
    print(line)
    LOG.append(line)


def main() -> int:
    from molbo import _compat
    from molbo.oracle import make_oracle

    # ---------------- A. DRD2 逐位回归 ----------------
    df = pd.read_parquet(POOL)
    sub = df.iloc[:PROBE_N]
    smiles = sub["smiles"].tolist()
    before = sub["score"].to_numpy()
    o = make_oracle("drd2")
    after = o.score(smiles)
    a_ok = bool(np.array_equal(before, after, equal_nan=True))
    log(f"A drd2_reproduce_parquet  n={len(smiles)}  bit_identical={a_ok}")
    if not a_ok:
        bad = np.flatnonzero(~np.isclose(before, after, rtol=0, atol=0, equal_nan=True))[:3]
        log(f"  mismatch idx={bad.tolist()} before={before[bad].tolist()} after={after[bad].tolist()}")

    # ---------------- B. 补列取值无关性 ----------------
    probe = [s for s in smiles if s is not None]
    with open(os.path.join(TMP, "_probe_smiles.json"), "w", encoding="utf-8") as fh:
        json.dump(probe, fh)
    b_ok = True
    for name in WANT:
        try:
            base = make_oracle(name).score(probe)
        except Exception as exc:  # shim 失败要立刻可见
            log(f"B {name:7s} LOAD_FAILED  {type(exc).__name__}: {str(exc).splitlines()[0][:100]}")
            b_ok = False
            continue
        out = os.path.join(TMP, f"_flip_{name}.npy")
        env = dict(os.environ, MOLBO_TREE_SHIM_FILL="1")
        code = (
            "import json,os,sys;import numpy as np;sys.path.insert(0,os.getcwd());"
            "from molbo.oracle import make_oracle;"
            f"s=json.load(open({os.path.join(TMP, '_probe_smiles.json')!r}));"
            f"np.save({out!r}, make_oracle({name!r}).score(s))"
        )
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                           capture_output=True, text=True)
        if r.returncode != 0:
            log(f"B {name:7s} FLIP_RUN_FAILED  {r.stderr.strip().splitlines()[-1][:120]}")
            b_ok = False
            continue
        flip = np.load(out)
        same = bool(np.array_equal(base, flip, equal_nan=True))
        b_ok &= same
        log(f"B {name:7s} fill0_vs_fill1_identical={same}  n={base.size}  "
            f"finite={np.isfinite(base).sum()}  mean={np.nanmean(base):+.4f} sd={np.nanstd(base):.4f}")

    # ---------------- C. 落盘 attestation ----------------
    info = {
        "schema": "tree_shim_attestation/v1",
        "compat": _compat.describe(),
        "checks": {
            "drd2_bit_identical_to_pool": a_ok,
            "missing_go_to_left_unread": b_ok,
            "probe_n": len(probe),
            "pool": POOL,
        },
        "verdict": "PASS" if (a_ok and b_ok) else "FAIL",
        "log": LOG,
    }
    os.makedirs("configs", exist_ok=True)
    with open("configs/sklearn_tree_shim.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    log(f"\nverdict={info['verdict']}  -> configs/sklearn_tree_shim.json")
    return 0 if info["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
