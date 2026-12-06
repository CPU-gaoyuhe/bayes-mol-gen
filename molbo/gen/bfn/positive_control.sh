#!/usr/bin/env bash
#SBATCH --job-name=B-ChemBFN-pos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=B-ChemBFN-pos-%j.log
set -eo pipefail
script=$(realpath "$0")
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
weights="$PWD/pretrained/zinc15_40m.pt"
revision=5c5f12ab6ace5e87731c94b4758eff847dd30408
digest=c1834426f6b3837e91091de5ad1c731c0c197804a04ab91b98a2e19a71c4e458
verify() { printf '%s  %s\n' "$digest" "$1" | sha256sum --check --status; }
if [[ "${1:-submit}" = submit ]]; then
    mkdir -p pretrained
    if ! verify "$weights" 2>/dev/null; then
        local_copy="${B_UPLOAD_DIR:-$PWD}/zinc15_40m.pt"
        tmp=$(mktemp "$PWD/pretrained/.zinc15_40m.XXXXXX")
        trap 'rm -f -- "$tmp"' EXIT
        if [[ -f "$local_copy" ]]; then
            cp "$local_copy" "$tmp"
        else
            curl -fL --retry 3 --connect-timeout 20 -o "$tmp" \
                "https://huggingface.co/suenoomozawa/ChemBFN/resolve/$revision/zinc15_40m.pt"
        fi
        verify "$tmp" || { echo "[ERROR] Checkpoint hash mismatch"; exit 1; }
        mv "$tmp" "$weights"
    fi
    echo "[OK] Official checkpoint verified"
    sbatch -p gpu_l40,gpu_l48 "$script" evaluate
    exit
fi
[[ "$1" = evaluate && -n "${SLURM_JOB_ID:-}" ]]
verify "$weights"
sha256sum --quiet -c configs/B_runtime.sha256
source molbo/gen/bfn/activate_bys.sh
export PYTHONPATH="${CHEMBFN_SRC:-$PWD/.envs/ChemBFN}:$PWD${PYTHONPATH:+:$PYTHONPATH}"
out="pilot/B_bfn_positive_j${SLURM_JOB_ID}"
mkdir -p "$out"
srun "$PYTHON" -u - "$weights" "$out" "$revision" "$digest" cuda 100 1000 <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import torch
from rdkit import Chem, RDLogger, rdBase
from bayesianflow_for_chem.model import ChemBFN

weights, output, revision, digest, device, draws_arg, steps_arg = sys.argv[1:]
draws, sample_steps = int(draws_arg), int(steps_arg)
out = Path(output)
codec = json.loads(Path("molbo/gen/bfn/chembfn_codec.json").read_text())
vocab = codec["vocab"]
if hashlib.sha256("\n".join(vocab).encode()).hexdigest() != "1e0b40666a56624e32f0fa84542e2faaeb75bc4ef90df44a13fd74b36516d2b5":
    raise ValueError("Project vocabulary differs from the official ChemBFN token order")
payload = torch.load(weights, map_location="cpu", weights_only=True)
assert len(vocab) == payload["hparam"]["num_vocab"] and vocab[:3] == ["<pad>", "<start>", "<end>"]
model = ChemBFN(**payload["hparam"])
model.load_state_dict(payload["nn"], strict=True)
model = model.to(device).eval()
torch.manual_seed(9000)
RDLogger.DisableLog("rdApp.error")

def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol) if mol is not None else None

rows = []
with torch.inference_mode(), (out/"samples.jsonl").open("w") as stream:
    for ids in model.sample(draws, 96, None, sample_step=sample_steps)[0].tolist():
        tokens = [vocab[i] for i in ids]
        sequence = "".join(tokens)
        official = sequence.split("<start>")[-1].split("<end>")[0].replace("<pad>", "")
        if tokens and tokens[0] == "<start>":
            tokens = tokens[1:]
        if "<end>" in tokens:
            tokens = tokens[:tokens.index("<end>")]
        while tokens and tokens[-1] == "<pad>":
            tokens.pop()
        raw = "".join(tokens)
        strict = None if any(t in vocab[:3] for t in tokens) else canonical(raw)
        row = dict(raw=raw, canonical=strict, upstream_smiles=official,
                   upstream_canonical=canonical(official))
        rows.append(row)
        stream.write(json.dumps(row) + "\n")
valid = [r["canonical"] for r in rows if r["canonical"]]
upstream = [r["upstream_canonical"] for r in rows if r["upstream_canonical"]]
summary = dict(model="zinc15_40m.pt", model_revision=revision, checkpoint_sha256=digest,
               code_revision=codec["revision"], device=device,
               gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
               torch=str(torch.__version__), rdkit=rdBase.rdkitVersion, sample_seed=9000,
               sample_steps=sample_steps, length=96, draws=len(rows), valid=len(valid),
               unique=len(set(valid)), valid_rate=len(valid)/len(rows),
               upstream_valid=len(upstream), upstream_valid_rate=len(upstream)/len(rows),
               strict_gate_pass=(len(valid) >= 80) if draws == 100 else None)
(out/"summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
