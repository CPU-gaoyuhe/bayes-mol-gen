"""E2 跨机一致性比对（对应 `deliver/interop/README.md` 的判据）。

判据
----
1. **NaN 掩码逐行必须一致**（非法串判为 nan 是契约要求）；
2. ``drd2 / jnk3 / gsk3b``：``max_abs_diff ≤ 1e-9``（同一 pkl 输出，非零即环境问题）；
3. ``qed / logp_sa``：允许跨 RDKit 版本漂移，但报 ``max_abs_diff`` 与漂移行号。

绕开 PyTDC
----------
E2 上 PyTDC 只有 sdist、装不上。本模块直接读 ``oracle/<name>_current.pkl``，
**指纹口径按 oracle 分开**（这是最容易错的地方）：

- ``drd2`` → Morgan **radius=3, useCounts=True, useFeatures=True**，计数折叠到 2048 桶；
- ``jnk3`` / ``gsk3b`` → ``GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)``。

混用会得到"看着像概率、其实是错的"分数（实测 JNK3 87/110 行漂移）。
另外 ``ToBitString()`` 返回 ASCII 的 ``'0'/'1'``（48/49），喂模型前**必须减 ``ord("0")``**。

用法::

    python -m molbo.wp2.verify_interop --pkl-dir oracle
    python -m molbo.wp2.verify_interop --pkl-dir oracle --out runs_online/interop_E2.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

STRICT = ("drd2", "jnk3", "gsk3b")
LOOSE = ("qed", "logp_sa")
TOL_STRICT = 1e-9


def _reference():
    ref = ROOT / "deliver" / "interop" / "reference_scores.csv"
    smi = ROOT / "deliver" / "interop" / "sample_110.smiles"
    if not ref.is_file() or not smi.is_file():
        raise SystemExit(
            f"缺少一致性样例：{ref} / {smi}。它们由组长在 deliver/interop/ 交付。"
        )
    with ref.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sample = [ln.rstrip("\n") for ln in smi.read_text(encoding="utf-8").splitlines()]
    return rows, sample


def direct_pkl_scorer(pkl_path: Path, kind: str):
    """绕过 PyTDC 直读权重；``kind`` 必须是 `drd2` / `jnk3` / `gsk3b` 之一。"""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    from molbo._compat import load_pickle_compat

    RDLogger.DisableLog("rdApp.*")
    clf = load_pickle_compat(pkl_path)

    def score(smiles):
        out = np.full(len(smiles), np.nan, dtype=float)
        for i, smi in enumerate(smiles):
            mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
            if mol is None:
                continue
            if kind == "drd2":
                sparse = AllChem.GetMorganFingerprint(
                    mol, 3, useCounts=True, useFeatures=True
                )
                feats = np.zeros((1, 2048), dtype=np.int32)
                for k, c in sparse.GetNonzeroElements().items():
                    feats[0, k % 2048] += c
            else:  # jnk3 / gsk3b
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                raw = np.frombuffer(fp.ToBitString().encode("ascii"), dtype=np.uint8)
                feats = (raw - ord("0")).astype(np.int32).reshape(1, -1)
            out[i] = float(clf.predict_proba(feats)[0, 1])
        return out

    return score


def compare(names, pkl_dir: Path | None, tol: float = TOL_STRICT):
    rows, sample = _reference()
    try:
        import rdkit

        rdkit_ver = rdkit.__version__
    except Exception:  # pragma: no cover
        rdkit_ver = "?"

    report = {"rdkit": rdkit_ver, "n": len(sample), "oracles": {}}
    for name in names:
        entry = {}
        try:
            if name in STRICT:
                if pkl_dir is None:
                    raise FileNotFoundError("需要 --pkl-dir 指向含 *_current.pkl 的目录")
                fn = direct_pkl_scorer(Path(pkl_dir) / f"{name}_current.pkl", name)
            else:
                from molbo.oracle import make_oracle

                fn = make_oracle(name).score
            got = np.asarray(fn(sample), dtype=float)
        except Exception as exc:
            entry = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
            report["oracles"][name] = entry
            continue

        want = np.array(
            [
                math.nan if r[name].strip().lower() in ("nan", "") else float(r[name])
                for r in rows
            ],
            dtype=float,
        )
        if got.shape != want.shape:
            report["oracles"][name] = {"status": "shape_mismatch"}
            continue

        mask_ok = bool(np.array_equal(np.isnan(got), np.isnan(want)))
        both = ~np.isnan(got) & ~np.isnan(want)
        diffs = np.abs(got[both] - want[both])
        max_diff = float(diffs.max()) if diffs.size else 0.0
        drift = np.where(~np.isnan(got) & ~np.isnan(want) & (np.abs(got - want) > tol))[0]
        strict = name in STRICT
        ok = mask_ok and (max_diff <= tol if strict else True)
        report["oracles"][name] = {
            "status": "pass" if ok else "fail",
            "nan_mask_match": mask_ok,
            "max_abs_diff": max_diff,
            "n_drift": int(drift.size),
            "drift_rows": drift[:20].tolist(),
            "strict": strict,
        }
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="跨机一致性比对")
    ap.add_argument("--oracle", nargs="+", default=list(LOOSE) + list(STRICT))
    ap.add_argument("--pkl-dir", default=None, help="含 <name>_current.pkl 的目录")
    ap.add_argument("--tol", type=float, default=TOL_STRICT)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    report = compare(a.oracle, Path(a.pkl_dir) if a.pkl_dir else None, a.tol)
    print(f"E2：rdkit {report['rdkit']} | 样本 {report['n']} 条\n")
    print(f"{'oracle':<10}{'状态':<10}{'NaN掩码一致':<14}{'max_abs_diff':<16}{'漂移行数':<10}")
    print("-" * 60)
    failed = False
    for name, r in report["oracles"].items():
        if r.get("status") == "unavailable":
            print(f"{name:<10}{'不可用':<10}{'—':<14}{'—':<16}{r['reason'][:36]}")
            failed = True
        else:
            tag = "通过" if r["status"] == "pass" else "不通过"
            failed |= r["status"] != "pass"
            print(
                f"{name:<10}{tag:<10}{str(r['nan_mask_match']):<14}"
                f"{r['max_abs_diff']:<16.3e}{r['n_drift']:<10}"
            )
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n[输出] {a.out}", file=sys.stderr)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
