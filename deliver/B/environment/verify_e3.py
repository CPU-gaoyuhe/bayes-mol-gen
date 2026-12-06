"""Score the E1 interop panel in the Experiment B scoring environment (CPU)."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from tdc import Oracle

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from molbo.oracle import make_oracle

INPUTS = {
    "sample_110.smiles": "ed4ad57dd747cfec6d9982c7c320cf65065e05741792e2d51510b488a1db535e",
    "reference_scores.csv": "fcacb74aeff4ea05de2e93221d7916387e4d5cb05f7de83edb6f1a2ac7b217b9",
}
WEIGHTS = {
    "drd2": "ef1f00e47d5e4670a45b0a4178db3c41b2e1aa9dad7113ac9d0f58e3f9d67532",
    "jnk3": "cde8576fb4fa3f60b9f258ff9cf1b9ff346eb50d196d5cbbe25965efc1864889",
    "gsk3b": "d3a20701b80e5179c88c3ad4dc3483dd7ab35c50dc055c6773a7f5b63e89b6d5",
}

def verified(path, expected, text=False):
    data = path.read_bytes()
    if text:
        data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA256 for {path.name}")
    return data

def run(weights, out):
    inputs = {n: verified(ROOT / "deliver/interop" / n, h, True).decode()
              for n, h in INPUTS.items()}
    sample = inputs["sample_110.smiles"].splitlines()
    ref = list(csv.DictReader(io.StringIO(inputs["reference_scores.csv"])))
    assert len(sample) == len(ref) == 110
    assert all(r["smiles"] == s and int(r["idx"]) == i for i, (r, s) in enumerate(zip(ref, sample)))
    valid = [Chem.MolFromSmiles(s) is not None for s in sample]
    assert valid == [True] * 100 + [False] * 10
    cols = {n: make_oracle(n).score(sample) for n in ("qed", "logp_sa")}
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp) / "oracle"
        model_dir.mkdir()
        for n, digest in WEIGHTS.items():
            name = f"{n}_current.pkl"
            (model_dir / name).write_bytes(verified(weights / name, digest))
        try:
            os.chdir(tmp)
            for n in WEIGHTS:
                oracle = Oracle(name=n.upper())
                cols[n] = np.array([oracle(s) if ok else math.nan for s, ok in zip(sample, valid)])
        finally:
            os.chdir(cwd)
    metrics = {}
    for n, values in cols.items():
        target = np.array([float(r[n]) for r in ref])
        finite = np.isfinite(target)
        mask_ok = bool(np.array_equal(np.isnan(values), np.isnan(target)))
        delta = np.abs(values[finite] - target[finite])
        max_diff = float(max(delta))
        drift = np.flatnonzero(finite)[delta > 1e-9].tolist()
        ok = mask_ok and bool(np.isfinite(delta).all()) and (n not in WEIGHTS or max_diff <= 1e-9)
        metrics[n] = dict(passed=bool(ok), nan_mask_match=mask_ok, max_abs_diff=max_diff, drift_rows=drift)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "scores.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["idx", "kind", "smiles", *cols])
        w.writerows([i, r["kind"], s, *(v[i] for v in cols.values())] for i, (r,s) in enumerate(zip(ref,sample)))
    gpu = subprocess.run(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"],
                         capture_output=True,text=True).stdout.strip() if shutil.which("nvidia-smi") else None
    result = dict(env_id="E3", scope="B workstation scoring; CPU", platform=platform.platform(),
                  python=platform.python_version(), interpreter=Path(sys.executable).name,
                  versions={n:version(n) for n in ("PyTDC","scikit-learn","numpy","scipy","rdkit")},
                  torch=torch.__version__, torch_cuda=torch.version.cuda, gpu_and_driver=gpu,
                  input_sha256_lf=INPUTS, weight_sha256=WEIGHTS, n_valid=100, n_invalid=10,
                  scores_sha256_lf=hashlib.sha256((out/"scores.csv").read_bytes()).hexdigest(),
                  oracles=metrics, passed=all(m["passed"] for m in metrics.values()))
    (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(metrics))
    return 0 if result["passed"] else 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    raise SystemExit(run(args.weights.resolve(), args.out.resolve()))
