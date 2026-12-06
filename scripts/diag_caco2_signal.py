"""诊断：caco2 上代理均值与真值/新颖度的秩相关（只读，不改任何交付物）。"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, ".")
from molbo.wp2.data import fingerprint, tanimoto_to_train
from molbo.wp2.run_pilot import ENDPOINTS, _subset, load_conflict_rows, load_endpoint, load_split
from molbo.wp2.uq import EnsembleUQ


def diag(ep, split_path, k=10):
    molecules = load_endpoint(ep, Path("data/tdc"))
    meta = ENDPOINTS[ep]
    task = meta["task"]
    split = load_split(split_path)
    conflict = set(load_conflict_rows(split_path))
    tr = _subset(molecules, split["train"], exclude=conflict)
    te = _subset(molecules, split["test"], exclude=conflict)
    Xtr = fingerprint([m.smiles for m in tr])
    Xte = fingerprint([m.smiles for m in te])
    ytr = np.array([m.y for m in tr], float)
    yte = np.array([m.y for m in te], float)
    model = EnsembleUQ(task=task, n_members=4, seed=1000).fit(Xtr, ytr)
    f = model.predict(Xte)
    hit = (yte >= -5.0) if ep == "caco2_wang" else (yte == 1)
    novelty = tanimoto_to_train(Xte.astype(np.uint8), Xtr.astype(np.uint8))  # =1-max_sim
    rho_y = spearmanr(f.mu, yte)
    rho_n = spearmanr(f.mu, novelty)
    top = np.argsort(-f.mu)[:k]
    bot = np.argsort(f.mu)[:k]
    print(
        f"{ep:12s} task={task:14s} n_tr={len(tr):4d} n_te={len(te):4d} "
        f"base={hit.mean():.4f} | rho(mu,y)={rho_y[0]:+.3f} (p={rho_y[1]:.3g}) "
        f"rho(mu,novelty)={rho_n[0]:+.3f} | top{k} hit={hit[top].mean():.3f} "
        f"bottom{k} hit={hit[bot].mean():.3f} | mu[{f.mu.min():.2f},{f.mu.max():.2f}] "
        f"yte[{yte.min():.2f},{yte.max():.2f}]"
    )


diag("caco2_wang", "configs/splits/caco2_wang.json")
diag("bbb_martins", "configs/splits/bbb_martins.json")
