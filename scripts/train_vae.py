#!/usr/bin/env python
"""Train the SMILES VAE backbone (M2).

Usage
-----
    python scripts/train_vae.py --data data/zinc250k.smiles --latent 56 \
        --out ckpt/vae_l56.pt --epochs 30 --batch 256 --seed 42

The checkpoint carries everything decode needs (state_dict, config, tokenizer,
data sha256), so ``pool_build`` never has to guess the preprocessing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import torch
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from molbo.gen.vae import (  # noqa: E402
    VAEConfig,
    SmilesTokenizer,
    SmilesVAE,
    collate,
    validity_rate,
    vae_loss,
)

RDLogger.DisableLog("rdApp.*")


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SmilesDataset(Dataset):
    def __init__(self, smiles: list[str]):
        self.smiles = smiles

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, i: int) -> str:
        return self.smiles[i]


def load_smiles(path: str, limit: int | None, dedup: bool = True) -> tuple[list[str], int]:
    raw = [ln.strip() for ln in open(path, encoding="utf-8") if ln.strip()]
    raw = raw[:limit] if limit else raw
    seen, keep = set(), []
    n_bad = 0
    for s in raw:
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumAtoms() == 0:
            n_bad += 1
            continue
        if dedup:
            if s in seen:
                continue
            seen.add(s)
        keep.append(s)
    return keep, n_bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/zinc250k.smiles")
    ap.add_argument("--latent", type=int, default=56)
    ap.add_argument("--out", default="ckpt/vae_l56.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=3000)
    ap.add_argument("--sample-temp", type=float, default=0.8)
    ap.add_argument("--pad-len", type=int, default=120)
    ap.add_argument("--holdout", type=int, default=10000)
    ap.add_argument("--eval-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="0 = use all rows")
    ap.add_argument("--smoke", action="store_true", help="2 minutes end-to-end")
    ap.add_argument("--resume", default="", help="checkpoint to continue training from")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = min(args.epochs, 2)
        args.limit = args.limit or 3000
        args.eval_n = 200
        args.warmup = 50

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = args.data
    smiles, n_bad = load_smiles(data, args.limit or None)
    rng = random.Random(args.seed)
    rng.shuffle(smiles)
    holdout = smiles[-args.holdout:] if len(smiles) > args.holdout * 2 else []
    train = smiles[: len(smiles) - len(holdout)]
    print(f"[data] {data}: total={len(smiles)} train={len(train)} "
          f"holdout={len(holdout)} invalid_dropped={n_bad}", flush=True)

    tok = SmilesTokenizer.build(train, pad_len=args.pad_len)
    cfg = VAEConfig(vocab_size=len(tok), latent=args.latent, beta=args.beta,
                    warmup_steps=args.warmup)
    model = SmilesVAE(cfg).to(device)

    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"[resume] from {args.resume}", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    dl = DataLoader(SmilesDataset(train), batch_size=args.batch, shuffle=True,
                    num_workers=4, collate_fn=lambda b: collate(b, tok),
                    drop_last=True, persistent_workers=False)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    step = 0
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        agg = {"ce": 0.0, "kl": 0.0, "n": 0}
        ep_t0 = time.time()
        for batch in dl:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            step += 1
            beta = args.beta * min(1.0, step / max(1, args.warmup))
            logits, mu, logvar = model(batch)
            loss, parts = vae_loss(logits, batch[:, 1:], mu, logvar, beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            agg["ce"] += parts["ce"] * batch.shape[0]
            agg["kl"] += parts["kl"] * batch.shape[0]
            agg["n"] += batch.shape[0]
            if step % 200 == 0:
                print(f"[step {step}] ce={parts['ce']:.4f} kl={parts['kl']:.3f} "
                      f"beta={beta:.3f} {(time.time()-ep_t0):.0f}s", flush=True)
        vrate = validity_rate(model, tok, args.eval_n, device,
                              temperature=args.sample_temp)
        rec = {"epoch": epoch, "ce": agg["ce"] / max(1, agg["n"]),
               "kl": agg["kl"] / max(1, agg["n"]), "valid": vrate,
               "sec": round(time.time() - ep_t0, 1)}
        history.append(rec)
        print(f"[epoch {epoch}] {rec}", flush=True)
        ckpt = {
            "model": model.state_dict(),
            "config": cfg.__dict__,
            "tok": tok.to_json(),
            "epoch": epoch,
            "history": history,
            "data": data,
            "data_sha256": sha256_of(data),
            "seed": args.seed,
        }
        torch.save(ckpt, args.out + ".tmp")
        os.replace(args.out + ".tmp", args.out)
    meta = {
        "out": args.out,
        "model_sha256": sha256_of(args.out),
        "data_sha256": sha256_of(data),
        "latent": args.latent,
        "vocab": len(tok),
        "epochs": args.epochs,
        "train_n": len(train),
        "holdout_n": len(holdout),
        "history": history,
        "wall_min": round((time.time() - t0) / 60, 2),
        "device": str(device),
        "torch": torch.__version__,
        "seed": args.seed,
    }
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ("model_sha256", "wall_min", "device",
                                           "train_n", "latent")}, ensure_ascii=False))
    print("VAE_TRAIN_DONE", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
