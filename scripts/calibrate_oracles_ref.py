#!/usr/bin/env python
"""在**同一参考集**上算五个 oracle 的分布 → 决定 z 尺度能否跨 oracle 通用。

输出 ``configs/oracle_refstats.json``：每个 oracle 的 μ/σ(ddof=0)/分位数/可辨识性指标，
外加 logP-SA 的**计算源声明**（RDKit 版本、算法、参考集指纹）。

可辨识性判据（决定"参考集均值为 0 + 跨 oracle 比 σ"能否同时成立）：
- ``sd_rel`` = σ / (q99 − q01)：σ 是否只是噪声尺度；
- ``distinct_frac``：参考集上取到 >1000 个不同值的比例（ML 打分器若几乎全 0 则为 0）；
- ``reps``：同 200 个分子重复打分两次，是否逐位相同（确定性）。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone, timedelta

import numpy as np
import rdkit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from molbo.oracle import ORACLE_NAMES, make_oracle  # noqa: E402

REF_CANDIDATES = (
    "data/zinc250k.smiles",
    "../data/zinc250k.smiles",
    "/mnt/i/论文/data/zinc250k.smiles",
)
REF_SHA256 = "df0aa677c770f15c9943684d6600cba8e7076c67be6a090c12f24da3aaa55b70"
REF_SEED = 20261205
REF_N = 10000
OUT = "configs/oracle_refstats.json"
BATCH = 256
TZ = timezone(timedelta(hours=8))
ORACLES = ("qed", "drd2", "jnk3", "gsk3b", "logp_sa")


def sha256_text_list(xs) -> str:
    h = hashlib.sha256()
    for x in xs:
        h.update(x.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_ref() -> tuple[list[str], str]:
    src = next((c for c in REF_CANDIDATES if os.path.exists(c)), None)
    if src is None:
        raise SystemExit("找不到参考集文件")
    with open(src, encoding="utf-8") as fh:
        raw = [x.strip() for x in fh if x.strip()]
    got = sha256_text_list(raw)
    if got != REF_SHA256:
        raise SystemExit(f"参考集 sha256 不符：{got}")
    uniq = sorted(set(raw))
    rng = np.random.default_rng(REF_SEED)
    idx = rng.choice(len(uniq), size=REF_N, replace=False)
    return [uniq[i] for i in idx], src


# σ_ref 可辨识性判据（D3 追加裁定）。全部判据只影响"标注"，不影响数值是否报出。
SD_IDENT_MIN_REL = 1e-3   # σ/(q99−q01) 下限：低于此视为浮点噪声尺度
UNIQ_MIN = 100            # 10k 参考集上的不同取值数下限：低于此 σ 是格点量化伪影


def main() -> int:
    ref, src = load_ref()
    probe = ref[:200]
    out = {
        "schema": "oracle_refstats/v1",
        "reference": {
            "source": src,
            "source_sha256": REF_SHA256,
            "n": REF_N,
            "seed": REF_SEED,
            "sample_sha256": sha256_text_list(ref),
        },
        "tooling": {
            "rdkit": rdkit.__version__,
            "numpy": np.__version__,
            "logp_impl": "rdkit.Chem.Crippen.MolLogP (raw, no transform)",
            "sa_impl": "rdkit.Chem.RDConfig.sascorer.calculateScore (Ertl & Schuffenhauer 2009)",
            "logpsa_scale": "0.5*z(logP)+0.5*(-z(SA)), z from configs/oracle_logpsa.json",
            "tdc_note": "DRD2/JNK3/GSK3B = TDC 预训练模型原始输出（未加符号变换）",
        },
        "std_ddof": 0,
        "oracles": {},
        "env_id": "E1",
        "created_at": datetime.now(TZ).isoformat(timespec="seconds"),
    }

    print(f"{'oracle':8s} {'n':>5s} {'mean':>9s} {'sd':>9s} {'q01':>9s} {'q99':>9s} "
          f"{'sd_rel':>7s} {'uniq':>6s} {'det':>4s}")
    for name in ORACLES:
        try:
            o = make_oracle(name)
            vals = np.full(len(ref), np.nan)
            for s in range(0, len(ref), BATCH):
                chunk = ref[s : s + BATCH]
                vals[s : s + len(chunk)] = o.score(chunk)
        except Exception as exc:  # 单个 oracle 失败不阻断，记入 JSON 后继续
            msg = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
            out["oracles"][name] = {"status": "load_failed", "error": msg}
            print(f"{name:8s} LOAD_FAILED  {msg[:80]}")
            continue
        ok = vals[np.isfinite(vals)]
        # 确定性复验
        p1 = o.score(probe)
        p2 = o.score(probe)
        det = bool(np.array_equal(p1, p2, equal_nan=True))
        q01, q99 = float(np.quantile(ok, 0.01)), float(np.quantile(ok, 0.99))
        sd = float(ok.std(ddof=0))
        span = q99 - q01
        sd_rel = float(sd / span) if span > 0 else None
        n_unique = int(np.unique(np.round(ok, 12)).size)
        # ── σ_ref 可辨识性标注：数值照报，只有标注随判据变化 ──────────────
        # 任一项不过 → 该 oracle 的 Δ/σ_ref 仍进表，但必须带 flag 一起读。
        if not det:
            sd_flag = "nondeterministic"   # 同一 SMILES 两次打分不同 → σ 无定义
        elif span <= 0.0:
            sd_flag = "degenerate"         # q99 == q01 → 分母恒 0
        elif sd_rel <= SD_IDENT_MIN_REL:
            sd_flag = "noise_floor"        # σ 仅浮点噪声量级 → Δ/σ_ref 被放大到无意义
        elif n_unique < UNIQ_MIN:
            sd_flag = "low_resolution"     # 取值格点过粗 → σ 是量化伪影
        else:
            sd_flag = "ok"
        ent = {
            "n_valid": int(ok.size),
            "mean": float(ok.mean()),
            "std": sd,
            "min": float(ok.min()),
            "max": float(ok.max()),
            "q01": q01,
            "q99": q99,
            "sd_rel": sd_rel,
            "n_unique_10k": n_unique,
            "deterministic": det,
            "sd_identifiable": sd_flag == "ok",
            "sd_flag": sd_flag,
        }
        out["oracles"][name] = ent
        print(f"{name:8s} {ok.size:5d} {ok.mean():9.4f} {sd:9.4f} {q01:9.4f} {q99:9.4f} "
              f"{'None' if sd_rel is None else format(sd_rel, '.3f'):>7} "
              f"{n_unique:6d} {str(det):>5s}  {sd_flag}")

    os.makedirs("configs", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"\n[ok] {OUT}")
    print(f"     rdkit={rdkit.__version__}  unknown_oracles={sorted(set(ORACLE_NAMES) - set(ORACLES))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
