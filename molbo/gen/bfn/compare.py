"""Paired fixed-pool BO vs random. Never pass unobserved oracle labels to EI."""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import tempfile
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.special import ndtr
from tdc import Oracle

CHECKSUMS = {"drd2": "76ea27f466cb3d1b4b451f4c5ab6430e",
             "jnk3": "d141d58b5ceda75784b14ed28851ae82"}
CHECKPOINT = "c1834426f6b3837e91091de5ad1c731c0c197804a04ab91b98a2e19a71c4e458"


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class TanimotoGP:
    """Exact fixed-kernel GP; update one observed kernel column per call."""
    def __init__(self, fps, budget):
        self.fps = fps
        self.projected = np.empty((budget, len(fps)))
        self.variance = np.ones(len(fps))
        self.response_mean = np.zeros(len(fps))
        self.constant_mean = np.zeros(len(fps))
        self.n = 0

    def observe(self, idx, value):
        previous = self.projected[:self.n]
        column = DataStructs.BulkTanimotoSimilarity(self.fps[idx], self.fps)
        pivot = np.sqrt(self.variance[idx] + 1e-4)
        row = (column - previous[:, idx] @ previous) / pivot
        self.response_mean += row * ((value - self.response_mean[idx]) / pivot)
        self.constant_mean += row * ((1 - self.constant_mean[idx]) / pivot)
        self.variance -= row ** 2
        self.projected[self.n] = row
        self.n += 1

    def propose(self, labels, remaining):
        y = np.asarray(labels)
        scale = y.std() if y.std() > 1e-12 else 1.0
        mu = (self.response_mean[remaining] - y.mean()*self.constant_mean[remaining]) / scale
        sigma = np.sqrt(np.maximum(self.variance[remaining], 1e-15))
        improvement = mu - (y.max() - y.mean()) / scale - 0.01
        z = improvement / sigma
        ei = improvement * ndtr(z) + sigma * np.exp(-0.5*z**2) / np.sqrt(2*np.pi)
        return int(remaining[np.argmax(ei)])


def run_arm(method, smiles, fps, order, initial, budget, score):
    labels, rows = [], []
    gp = TanimotoGP(fps, budget) if method == "ei" else None
    available = np.ones(len(smiles), dtype=bool)
    for i in range(budget):
        if i < initial or method == "random":
            idx = int(order[i])
        else:
            # Preserve a seeded priority order for exact acquisition ties.
            idx = gp.propose(labels, order[available[order]])
        assert available[idx]
        value = float(score(smiles[idx]))
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid oracle output at pool row {idx}")
        if gp is not None:
            gp.observe(idx, value)
        labels.append(value)
        available[idx] = False
        rows.append(dict(call=i + 1, pool_row=idx, smiles=smiles[idx],
                         score=value, best=max(labels)))
    return rows


def package_oracles(src, dest):
    dest.mkdir()
    for name, expected in CHECKSUMS.items():
        path = src / f"{name}_current.pkl"
        with path.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != expected:
                raise ValueError(f"Oracle checksum mismatch: {name}")
        shutil.copyfile(path, dest / path.name)


def compare(args):
    out = args.out.resolve()
    budgets = sorted(set(args.budgets))
    if not 1 <= args.initial < budgets[0] or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Check initialization size, budgets and seeds")
    RDLogger.DisableLog("rdApp.warning")
    results = []
    means = []
    source = args.oracle_dir.resolve()
    parent = Path.cwd()
    with tempfile.TemporaryDirectory() as scratch:
        package_oracles(source, Path(scratch) / "oracle")
        os.chdir(scratch)
        try:
            # Strict evaluators surface scoring failures instead of a fallback zero.
            scorers = {name: Oracle(name=name.upper()).evaluator_func for name in CHECKSUMS}
            for seed in args.seeds:
                d = out / f"seed{seed}"
                meta = json.loads((d / "pool.json").read_text())
                data = (d / "pool.smi").read_bytes()
                if (hashlib.sha256(data).hexdigest() != meta["pool_sha256"]
                        or meta["checkpoint_sha256"] != CHECKPOINT or meta["seed"] != seed):
                    raise ValueError("Pool provenance mismatch")
                smiles = data.decode().splitlines()
                if len(set(smiles)) != len(smiles) or len(smiles) <= budgets[-1]:
                    raise ValueError("Need a unique pool larger than the scoring budget")
                fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
                fps = [fp.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
                order = np.random.default_rng(seed).permutation(len(smiles))
                for name, score in scorers.items():
                    arms = {}
                    for method in ("random", "ei"):
                        trace = run_arm(method, smiles, fps, order, args.initial, budgets[-1], score)
                        save_table(d / f"{name}_{method}_trace.csv", trace)
                        arms[method] = trace
                    assert arms["ei"][:args.initial] == arms["random"][:args.initial]
                    for b in budgets:
                        ei = np.array([r["best"] for r in arms["ei"][:b]])
                        rand = np.array([r["best"] for r in arms["random"][:b]])
                        results.append(dict(oracle=name, seed=seed, budget=b, best_ei=ei[-1],
                            best_random=rand[-1], delta_best=ei[-1]-rand[-1],
                            auc_ei=ei.mean(), auc_random=rand.mean(), delta_auc=(ei-rand).mean()))
        finally:
            os.chdir(parent)
    save_table(out / "paired.csv", results)
    for oracle in CHECKSUMS:
        for b in budgets:
            rows = [r for r in results if r["oracle"] == oracle and r["budget"] == b]
            entry = dict(oracle=oracle, budget=b, pairs=len(rows))
            for metric in ("best", "auc"):
                delta = np.array([r["delta_"+metric] for r in rows])
                for method in ("ei", "random"):
                    entry[f"mean_{metric}_{method}"] = np.mean([r[metric+"_"+method] for r in rows])
                entry[f"mean_delta_{metric}"] = delta.mean()
                entry[f"median_delta_{metric}"] = np.median(delta)
                entry[f"wins_{metric}"] = int((delta > 1e-12).sum())
                entry[f"ties_{metric}"] = int((abs(delta) <= 1e-12).sum())
                entry[f"fraction_positive_{metric}"] = entry[f"wins_{metric}"] / len(delta)
                if len(delta) <= 5:
                    medians = [np.median(sample) for sample in product(delta, repeat=len(delta))]
                else:
                    rng = np.random.default_rng(271828)
                    medians = np.median(rng.choice(delta, (10000, len(delta))), axis=1)
                low, high = np.quantile(medians, [0.025, 0.975])
                entry[f"median_delta_{metric}_ci_low"] = low
                entry[f"median_delta_{metric}_ci_high"] = high
            means.append(entry)
    save_table(out / "summary.csv", means)
    config = dict(seeds=args.seeds, budgets=budgets, initial=args.initial,
        kernel="Tanimoto, Morgan binary radius 2, 2048 bits", jitter=1e-4,
        acquisition="sequential EI", xi_standardized=0.01, target="oracle score",
        auc="mean of best-so-far at calls 1..B, initialization included",
        baseline="uniform without replacement", environment=platform.platform(),
        oracle_md5=CHECKSUMS, checkpoint_sha256=CHECKPOINT,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        versions={p: version(p) for p in ("PyTDC", "rdkit", "numpy", "scikit-learn", "scipy")})
    (out / "comparison.json").write_text(json.dumps(config, indent=2))
    for r in means:
        print(r["oracle"], r["budget"], "mean delta best", r["mean_delta_best"],
              "mean delta AUC", r["mean_delta_auc"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="Directory with seedN/pool.smi and pool.json")
    parser.add_argument("--oracle-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--budgets", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--initial", type=int, default=10)
    compare(parser.parse_args())
