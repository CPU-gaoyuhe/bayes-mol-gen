#!/usr/bin/env python
"""生成 logP-SA 归一化常数（``configs/oracle_logpsa.json``）。

口径（组级决策 2026-12-05）
--------------------------
z-score 复合：``score = 0.5·z(logP) + 0.5·(−z(SA))``，越大越好。

常数**不来自候选池**，而来自一个独立的 ZINC 参考集：
- 来源：``data/zinc250k.smiles``（文档化 sha256 ``df0aa677…``）
- 规模：n = 10000
- 抽取：``sorted(set(raw))`` 后 ``np.random.default_rng(REF_SEED).choice``，
  与 ``scripts/build_pool.py`` 同一算法，但 **REF_SEED / n 都与任何 run/pool 的
  seed 集合不相交**（run 用 0–4 与 1000–1009，池 seed 另行登记）。

因此常数是"先于实验固定"的常数，不随候选池变化；换参考集必须重生成并记录新 sha256。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from molbo.oracle import _logp, _sa  # noqa: E402

REF_SOURCE_CANDIDATES = (
    "data/zinc250k.smiles",
    "../data/zinc250k.smiles",
    "/mnt/i/论文/data/zinc250k.smiles",
)
REF_SOURCE_SHA256 = "df0aa677c770f15c9943684d6600cba8e7076c67be6a090c12f24da3aaa55b70"
REF_SEED = 20261205
REF_N = 10000
OUT = "configs/oracle_logpsa.json"
TZ = timezone(timedelta(hours=8))


def sha256_text_list(xs) -> str:
    h = hashlib.sha256()
    for x in xs:
        h.update(x.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="ZINC 参考集文件；默认按候选路径探测")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)

    src = args.source
    if src is None:
        for c in REF_SOURCE_CANDIDATES:
            if os.path.exists(c):
                src = c
                break
    if src is None or not os.path.exists(src):
        raise SystemExit(
            "缺少参考集文件；候选路径均不存在：\n  " + "\n  ".join(REF_SOURCE_CANDIDATES)
        )
    with open(src, encoding="utf-8") as fh:
        raw = [x.strip() for x in fh if x.strip()]
    src_sha = sha256_text_list(raw)
    if src_sha != REF_SOURCE_SHA256:
        raise SystemExit(f"参考集 sha256 不符：{src_sha} != {REF_SOURCE_SHA256}")

    uniq = sorted(set(raw))
    rng = np.random.default_rng(REF_SEED)
    idx = rng.choice(len(uniq), size=REF_N, replace=False)
    ref = [uniq[i] for i in idx]

    lp = _logp(ref)
    sa = _sa(ref)
    lp_ok, sa_ok = lp[np.isfinite(lp)], sa[np.isfinite(sa)]
    if lp_ok.size < REF_N or sa_ok.size < REF_N:
        print(f"[warn] 参考集有非法分子：logP {REF_N - lp_ok.size} / SA {REF_N - sa_ok.size}")

    cfg = {
        "schema": "oracle_logpsa/v1",
        "oracle": "logp_sa",
        "scheme": "0.5*z(logP) + 0.5*(-z(SA))",
        "std_ddof": 0,
        "logp_mean": float(lp_ok.mean()),
        "logp_std": float(lp_ok.std(ddof=0)),
        "sa_mean": float(sa_ok.mean()),
        "sa_std": float(sa_ok.std(ddof=0)),
        "reference": {
            "source": src,
            "source_sha256": src_sha,
            "source_n_lines": len(raw),
            "n_unique": len(uniq),
            "n": REF_N,
            "seed": REF_SEED,
            "sample_sha256": sha256_text_list(ref),
            "logp_q01": float(np.quantile(lp_ok, 0.01)),
            "logp_q99": float(np.quantile(lp_ok, 0.99)),
            "sa_q01": float(np.quantile(sa_ok, 0.01)),
            "sa_q99": float(np.quantile(sa_ok, 0.99)),
            "logp_min": float(lp_ok.min()),
            "logp_max": float(lp_ok.max()),
            "sa_min": float(sa_ok.min()),
            "sa_max": float(sa_ok.max()),
        },
        "note": "常数先于实验固定，不依赖候选池；换参考集须重生成并更新 manifest 引用",
        "env_id": "E1",
        "created_at": datetime.now(TZ).isoformat(timespec="seconds"),
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    s = 0.5 * (lp_ok - cfg["logp_mean"]) / cfg["logp_std"] - 0.5 * (sa_ok - cfg["sa_mean"]) / cfg["sa_std"]
    print(f"[ok] {args.out}")
    print(f"     logP  mu={cfg['logp_mean']:.4f} sd={cfg['logp_std']:.4f}  "
          f"q01/q99={cfg['reference']['logp_q01']:.3f}/{cfg['reference']['logp_q99']:.3f}")
    print(f"     SA    mu={cfg['sa_mean']:.4f} sd={cfg['sa_std']:.4f}  "
          f"q01/q99={cfg['reference']['sa_q01']:.3f}/{cfg['reference']['sa_q99']:.3f}")
    print(f"     score on ref: min={s.min():.3f} mean={s.mean():.3f} max={s.max():.3f}")
    print(f"     ref sample sha256={cfg['reference']['sample_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
