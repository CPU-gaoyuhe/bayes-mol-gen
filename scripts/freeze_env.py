#!/usr/bin/env python
"""scripts/freeze_env.py —— 生成 ``requirements.lock`` 与 ``env.txt``（不依赖 pip）。

为什么不用 ``pip freeze``：本机 venv 上 ``pip list`` 会挂起 >3 min（已实测），
``importlib.metadata`` 直接读 ``*.dist-info`` 是秒回且等价的路径。

    python scripts/freeze_env.py --env-id E1 --out .
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata

KEY_PACKAGES = (
    "torch",
    "rdkit",
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "matplotlib",
    "pyyaml",
    "tdc",
    "joblib",
    "tqdm",
)


def _dist_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _all_dists() -> list[str]:
    out = []
    for d in metadata.distributions():
        name = (d.metadata["Name"] or "").strip()
        ver = (d.version or "").strip()
        if name and ver:
            out.append(f"{name}=={ver}")
    # 排序时忽略大小写，保证三机 diff 干净
    return sorted(set(out), key=lambda s: s.lower())


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _gpu() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=20,
        ).strip().replace("\n", " | ")
    except Exception:
        return "n/a"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", default="E1")
    ap.add_argument("--out", default=".")
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)

    lock_lines = _all_dists()
    lock_text = (
        "# requirements.lock —— 由 scripts/freeze_env.py 生成，勿手改\n"
        f"# env_id={args.env_id}  label={args.label or '-'}\n"
        + "\n".join(lock_lines)
        + "\n"
    )
    lock_path = os.path.join(args.out, "requirements.lock")
    with open(lock_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(lock_text)

    key = {p: _dist_version(p) for p in KEY_PACKAGES}
    sha = _sha256_text(lock_text)
    env = {
        "env_id": args.env_id,
        "label": args.label,
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "hostname": platform.node(),
        "gpu": _gpu(),
        "packages": key,
        "missing": [k for k, v in key.items() if v is None],
        "requirements_lock_sha256": sha,
        "n_dists": len(lock_lines),
        "molbo_version": _dist_version("molbo") or "source-tree",
    }
    env_path = os.path.join(args.out, "env.txt")
    with open(env_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(env, ensure_ascii=False, indent=2) + "\n")

    print(f"[ok] {lock_path}  ({len(lock_lines)} dists, sha256={sha[:16]}…)")
    print(f"[ok] {env_path}  python={env['python']} missing={env['missing']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
