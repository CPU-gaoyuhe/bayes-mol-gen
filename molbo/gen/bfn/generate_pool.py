"""Generate unlabelled independent pools from the released ChemBFN checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from rdkit import Chem, RDLogger, rdBase

from bayesianflow_for_chem.model import ChemBFN

CHECKPOINT = "c1834426f6b3837e91091de5ad1c731c0c197804a04ab91b98a2e19a71c4e458"


def generate(args):
    torch.set_float32_matmul_precision(args.matmul_precision)
    weights = Path(os.environ.get("CHEMBFN_WEIGHTS", "pretrained/zinc15_40m.pt"))
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT:
            raise ValueError("Checkpoint checksum mismatch")
    codec = json.loads(Path(__file__).with_name("chembfn_codec.json").read_text())
    vocab = codec["vocab"]
    if hashlib.sha256("\n".join(vocab).encode()).hexdigest() != "1e0b40666a56624e32f0fa84542e2faaeb75bc4ef90df44a13fd74b36516d2b5":
        raise ValueError("Unexpected token order")
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    model = ChemBFN(**payload["hparam"])
    model.load_state_dict(payload["nn"], strict=True)
    model.to(args.device).eval()
    RDLogger.DisableLog("rdApp.error")
    for seed in args.seeds:
        out = args.out / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        sample_seed = 9000 + seed
        torch.manual_seed(sample_seed)
        rows, valid = {}, 0
        with torch.inference_mode():
            for start in range(0, args.draws, args.batch):
                count = min(args.batch, args.draws - start)
                ids, _ = model.sample(count, 96, None, sample_step=args.steps)
                for tokens in ids.tolist():
                    if tokens and tokens[0] == 1:
                        tokens = tokens[1:]
                    if 2 in tokens:
                        tokens = tokens[:tokens.index(2)]
                    while tokens and tokens[-1] == 0:
                        tokens.pop()
                    if not tokens or min(tokens) < 3:
                        continue
                    mol = Chem.MolFromSmiles("".join(vocab[t] for t in tokens))
                    if mol is not None:
                        valid += 1
                        rows[Chem.MolToSmiles(mol)] = None
                print(f"seed={seed} draws={start+count} unique={len(rows)}", flush=True)
        data = ("\n".join(rows) + "\n").encode()
        (out / "pool.smi").write_bytes(data)
        manifest = dict(seed=seed, sample_seed=sample_seed, draws=args.draws, valid=valid,
                        unique=len(rows), sequence_length=96, sampling_steps=args.steps,
                        batch=args.batch, device=args.device, torch=str(torch.__version__),
                        gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                        matmul_precision=args.matmul_precision,
                        rdkit=rdBase.rdkitVersion, cpu_threads=torch.get_num_threads(),
                        checkpoint_sha256=CHECKPOINT, upstream_revision=codec["revision"],
                        pool_sha256=hashlib.sha256(data).hexdigest())
        (out / "pool.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--draws", type=int, default=192)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--matmul-precision", choices=["highest", "high"], default="highest")
    generate(parser.parse_args())
