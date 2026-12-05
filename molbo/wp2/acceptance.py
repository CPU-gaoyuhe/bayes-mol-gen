"""E2 侧的划分验收（等价于组长 `scripts/make_splits.py --check`）。

为什么需要这一层
----------------
组长的 `do_check()` 把临时目录写死成 ``Path("/tmp/_splitchk")``。Windows 上
``/tmp`` 解析为当前盘根的 ``\\tmp``，沙箱/权限往往不允许，直接
``PermissionError: [WinError 5]``。

本模块**不改组长的脚本**，只复用其中的 ``build()`` 与 digest 口径，
把临时目录换成系统临时目录。三个布尔值的含义与 ``--check`` 完全相同：

- ``smiles_only``   必须 True（与版本无关）
- ``scaffold_only`` True 则分组一致
- ``inchikey_only`` False 说明 RDKit 版本漂移（E1=2023.09.6 / E2=2026.09.3），非划分错误

用法::

    python -m molbo.wp2.acceptance
    python -m molbo.wp2.acceptance --endpoints herg --json runs_online/split_check.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # molbo/wp2/xxx.py -> 仓库根

ENDPOINTS = ("caco2_wang", "bbb_martins", "herg")


def _import_make_splits():
    """组长脚本不在包里，按路径导入。"""
    scripts = ROOT / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import make_splits  # noqa: E402

    return make_splits


def _rdkit() -> str:
    try:
        import rdkit

        return rdkit.__version__
    except Exception:  # pragma: no cover
        return "?"


def check(endpoints=ENDPOINTS, data_dir: Path | None = None):
    """返回 ``[{endpoint, src_sha, smiles_only, scaffold_only, inchikey_only}]``。"""
    ms = _import_make_splits()
    data_dir = Path(data_dir) if data_dir else ROOT / "data" / "tdc"
    scratch = Path(tempfile.mkdtemp(prefix="splitchk_"))
    results = []
    try:
        for ep in endpoints:
            obj = json.loads(
                (ROOT / "configs" / "splits" / f"{ep}.json").read_text(encoding="utf-8")
            )
            src = data_dir / f"{ep}.tab"
            if not src.is_file():
                raise FileNotFoundError(f"缺源表 {src}（先放 data/tdc/）")
            same_src = ms.sha256_file(src) == obj["source"]["sha256"]

            fresh = ms.build(ep, data_dir, scratch / ep, scratch / f"{ep}_rows")
            rec = {
                "endpoint": ep,
                "src_sha": same_src,
                "smiles_only": fresh["digests"]["smiles_only"] == obj["digests"]["smiles_only"],
                "scaffold_only": fresh["digests"]["scaffold_only"]
                == obj["digests"]["scaffold_only"],
                "inchikey_only": fresh["digests"]["inchikey_only"]
                == obj["digests"]["inchikey_only"],
                "counts_match": fresh["counts"] == obj["counts"],
                "counts": fresh["counts"],
            }
            results.append(rec)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="划分验收（Windows 兼容）")
    ap.add_argument("--endpoints", nargs="+", default=list(ENDPOINTS))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--json", default=None, help="把结果写成 JSON")
    a = ap.parse_args(argv)

    results = check(a.endpoints, a.data_dir)

    print(f"环境：rdkit {_rdkit()}")
    print(f"{'端点':<14}{'src_sha':<10}{'smiles_only':<14}{'scaffold_only':<16}{'inchikey_only'}")
    print("-" * 72)
    for r in results:
        print(
            f"{r['endpoint']:<14}{str(r['src_sha']):<10}{str(r['smiles_only']):<14}"
            f"{str(r['scaffold_only']):<16}{r['inchikey_only']}"
        )
        if not r["counts_match"]:
            print(f"    ⚠ counts 与组长 JSON 不一致：{r['counts']}")
    print("-" * 72)

    ok = all(r["smiles_only"] and r["src_sha"] for r in results)
    print("判定：smiles_only 全 True 且源哈希一致 →", "通过" if ok else "不通过")
    print(
        "提示：scaffold_only= False 且 smiles_only=True 说明 RDKit 版本漂移；"
        "inchikey_only=False 同理。两者都不是划分错误。"
    )
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(
            json.dumps({"rdkit": _rdkit(), "results": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[输出] {a.json}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
