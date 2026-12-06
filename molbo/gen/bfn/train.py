"""Train the upstream discrete ChemBFN on structure-only SMILES, and audit raw samples."""
import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import torch
from rdkit import Chem, RDLogger
from bayesianflow_for_chem.model import ChemBFN


# Keep bracket atoms, halogens and two-digit ring labels intact in ZINC SMILES.
SMILES_TOKEN = re.compile(r"\[[^\[\]]+\]|Cl|Br|%[0-9]{2}|.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int)
    duration.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tokenizer", choices=["char", "smiles", "chembfn"], default="char")
    parser.add_argument("--sample-steps", type=int)
    args = parser.parse_args()
    reference = args.tokenizer == "chembfn"
    if args.epochs is not None and not reference:
        parser.error("--epochs requires the chembfn training recipe")
    if args.sample_steps is None:
        args.sample_steps = 1000 if reference else 32
    if any(x is not None and x < 1 for x in (args.steps, args.epochs, args.batch, args.samples, args.sample_steps)):
        parser.error("training and sampling counts must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.data.read_bytes()
    lines = raw.decode("utf-8").splitlines()
    if reference:
        codec = json.loads(Path(__file__).with_name("chembfn_codec.json").read_text())
        tokenize = re.compile(codec["pattern"]).findall
        vocab = codec["vocab"]
    else:
        tokenize = SMILES_TOKEN.findall if args.tokenizer == "smiles" else list
        alphabet = {token for smiles in lines for token in tokenize(smiles)}
        vocab = ["<pad>", "<start>", "<end>"] + sorted(alphabet)
    lookup = {token: i for i, token in enumerate(vocab)}
    length = 96
    kept = [s for s in lines if 0 < len(s) <= length - 2]
    dtype = torch.uint8 if len(vocab) <= 256 else torch.int32
    tokens = torch.zeros(len(kept), length, dtype=dtype)
    for i, smiles in enumerate(kept):
        parts = tokenize(smiles)
        if "".join(parts) != smiles:
            raise ValueError(f"Tokenizer failed to preserve input row {i}")
        seq = [1] + [lookup[token] for token in parts] + [2]
        tokens[i, :len(seq)] = torch.tensor(seq, dtype=dtype)
    perm = torch.randperm(len(kept), generator=torch.Generator().manual_seed(42))
    nval = max(1, len(kept) // 20)
    valid, train = perm[:nval], perm[nval:]
    if not len(train):
        raise ValueError("empty training split")
    batches = math.ceil(len(train) / args.batch)
    if args.steps is None:
        args.steps = args.epochs * batches if args.epochs else 7500
    torch.manual_seed(args.seed)
    config = dict(num_vocab=len(vocab), channel=128, num_layer=3, num_head=4)
    signature = dict(config=config, vocab=vocab, length=length, batch=args.batch, seed=args.seed,
                     data_sha256=hashlib.sha256(raw).hexdigest())
    if args.tokenizer != "char":
        signature["tokenizer"] = args.tokenizer
    if reference:
        signature.update(recipe="upstream_adapted_v1", codec_pattern=codec["pattern"],
                         lr=5e-5, warmup=1000)
    device = torch.device(args.device)
    model = ChemBFN(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    checkpoint = args.out / "model.pt"
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if signature != state["signature"]:
            raise ValueError("checkpoint/config mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        start = state["step"]
        if args.steps < start:
            raise ValueError("target step precedes checkpoint")
    def batch_loss(rows):
        x = tokens[rows].to(device=device, dtype=torch.long)
        t = torch.rand((len(x), 1, 1), device=device)
        return model.cts_loss(x, t, None)[0]

    started = time.monotonic()
    order = None
    for step in range(start + 1, args.steps + 1):
        model.train()
        optimizer.zero_grad()
        if reference:
            epoch, offset = divmod(step - 1, batches)
            if offset == 0 or order is None:
                rng = torch.Generator().manual_seed(args.seed + epoch)
                order = train[torch.randperm(len(train), generator=rng)]
            rows = order[offset * args.batch:(offset + 1) * args.batch]
            optimizer.param_groups[0]["lr"] = signature["lr"] * min(1, step / signature["warmup"])
        else:
            rows = train[torch.randint(len(train), (args.batch,))]
        loss = batch_loss(rows)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite training loss at {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0 or step == args.steps:
            model.eval()
            with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []), torch.no_grad():
                torch.manual_seed(42)
                val = float(torch.stack([batch_loss(valid[torch.randint(len(valid), (args.batch,))])
                                         for _ in range(8)]).mean())
            if not torch.isfinite(torch.tensor(val)):
                raise FloatingPointError("nonfinite validation loss")
            print(json.dumps(dict(step=step, train_loss=loss.item(), val_loss=val)), flush=True)
            torch.save(dict(step=step, signature=signature, model=model.state_dict(),
                            optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None),
                       checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").replace(checkpoint)
    model.eval()
    torch.manual_seed(args.seed + 9000)
    RDLogger.DisableLog("rdApp.error")
    rows = []
    for offset in range(0, args.samples, args.batch):
        ids, _ = model.sample(min(args.batch, args.samples-offset), length, None, sample_step=args.sample_steps)
        for row in ids.tolist():
            if reference:
                upstream_smi = "".join(vocab[i] for i in row).split("<start>")[-1].split("<end>")[0].replace("<pad>", "")
            # Only external padding is ignored. Internal special tokens invalidate a sample.
            if row and row[0] == 1:
                row = row[1:]
            if 2 in row:
                row = row[:row.index(2)]
            while row and row[-1] == 0:
                row.pop()
            smi = "".join(vocab[i] for i in row)
            mol = Chem.MolFromSmiles(smi) if row and min(row) >= 3 else None
            rows.append(dict(raw=smi, canonical=Chem.MolToSmiles(mol) if mol is not None else None))
            if reference:
                upstream_mol = Chem.MolFromSmiles(upstream_smi) if upstream_smi else None
                rows[-1].update(upstream_smiles=upstream_smi,
                                upstream_canonical=Chem.MolToSmiles(upstream_mol) if upstream_mol is not None else None)
    (args.out/"samples.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
    valid_smiles = [r["canonical"] for r in rows if r["canonical"]]
    # Same mutually exclusive failure categories used to audit the CPU baseline.
    failures = dict(empty=0, special_token=0, unbalanced_parentheses=0,
                    other_parse_failure=0, chemical_sanitization_failure=0)
    for row in rows:
        if row["canonical"]:
            continue
        smi = row["raw"]
        if not smi:
            reason = "empty"
        elif "<start>" in smi or "<pad>" in smi:
            reason = "special_token"
        elif smi.count("(") != smi.count(")"):
            reason = "unbalanced_parentheses"
        elif Chem.MolFromSmiles(smi, sanitize=False) is None:
            reason = "other_parse_failure"
        else:
            reason = "chemical_sanitization_failure"
        failures[reason] += 1
    summary = dict(seed=args.seed, steps=args.steps, tokenizer=args.tokenizer, failures=failures,
                   input_rows=len(lines), train_rows=len(train),
                   val_rows=len(valid), length_excluded=len(lines)-len(kept), draws=len(rows),
                   valid=len(valid_smiles), valid_rate=len(valid_smiles)/len(rows), unique=len(set(valid_smiles)),
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   seconds=time.monotonic()-started, device=str(device),
                   peak_gpu_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None)
    if reference:
        upstream_valid = sum(bool(r["upstream_canonical"]) for r in rows)
        summary.update(recipe=signature["recipe"], batch=args.batch, sample_steps=args.sample_steps,
                       epochs_completed=args.steps // batches, batches_per_epoch=batches,
                       learning_rate=signature["lr"], warmup_steps=signature["warmup"],
                       upstream_valid=upstream_valid, upstream_valid_rate=upstream_valid/len(rows))
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
