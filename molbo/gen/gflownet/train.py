"""Single-threaded, budget-counted runner for the GFNOrg block-graph flow matcher."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import QED
import gflownet as upstream


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oracle", choices=["qed", "drd2", "jnk3"], default="qed")
    p.add_argument("--budget", type=int, default=100)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if min(args.budget, args.draws) < 1:
        p.error("budget and draws must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    cfg = upstream.parser.parse_args([])
    cfg.nemb, cfg.num_conv_steps = 64, 3
    cfg.replay_mode, cfg.reward_norm, cfg.reward_exp = "online", 1.0, 1.0
    cfg.R_min = 1e-8
    blocks = Path(upstream.__file__).parent / "resources/blocks_PDB_105.json"
    data = upstream.Dataset(cfg, str(blocks), device, floatX=torch.float)
    data.train_rng = np.random.RandomState(args.seed)
    model = upstream.make_model(cfg, data.mdp).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    if args.oracle == "qed":
        score = QED.qed
    else:
        from tdc import Oracle
        oracle = Oracle(name=args.oracle.upper())
        score = lambda mol: float(oracle(Chem.MolToSmiles(mol)))
    args.out.mkdir(exist_ok=True, parents=True)
    trace = []
    best = None
    def reward(state):
        nonlocal best
        mol = state.mol
        value = float(score(mol)) if mol is not None else float("nan")
        if np.isfinite(value):
            best = value if best is None else max(best, value)
        trace.append(dict(call=len(trace)+1, smiles=state.smiles if mol is not None else "",
                          score=value if np.isfinite(value) else None, best=best))
        return max(value, cfg.R_min) if np.isfinite(value) else cfg.R_min

    # Exactly one terminal evaluation per sampled training trajectory, including repeats.
    data._get_reward = reward
    data.set_sampling_model(model, None, sample_prob=1)
    while len(trace) < args.budget:
        with torch.no_grad():
            batch = data.sample2batch(data.sample(min(4, args.budget-len(trace))))
        parents, idx, actions, r, states, done, _ = batch
        stem, glob = model(parents, None)
        log_flow = model.index_output_by_action(parents, stem, glob[:, 0], actions)
        inflow = torch.zeros_like(r).index_add_(0, idx, log_flow.exp())
        stem, glob = model(states, None)
        outflow = model.sum_output(states, stem.exp(), glob[:, 0].exp())
        error = ((cfg.log_reg_c + inflow).log() -
                 (cfg.log_reg_c + r + (1-done)*outflow).log()).square()
        loss = cfg.leaf_coef*(error*done).sum()/done.sum().clamp_min(1)
        loss += (error*(1-done)).sum()/(1-done).sum().clamp_min(1)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite flow loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert len(trace) == args.budget
    (args.out/"trace.jsonl").write_text("".join(json.dumps(x)+"\n" for x in trace), encoding="utf8")
    checkpoint = args.out/"model.pt"
    torch.save(model.state_dict(), checkpoint)
    # Freeze policy for the validity gate. These draws do not query the oracle.
    model.eval()
    data.random_action_prob = 0
    data._get_reward = lambda _: 1.0
    draws = []
    with torch.no_grad():
        for _ in range(args.draws):
            data._get_sample_model()
            mol = data.sampled_mols[-1][1].mol
            smi = Chem.MolToSmiles(mol) if mol is not None else ""
            valid = bool(smi) and Chem.MolFromSmiles(smi) is not None
            draws.append(dict(smiles=smi, valid=valid))
    (args.out/"samples.jsonl").write_text("".join(json.dumps(x)+"\n" for x in draws), encoding="utf8")
    count = sum(x["valid"] for x in draws)
    summary = dict(seed=args.seed, oracle=args.oracle, budget=args.budget, calls=len(trace), best=best,
                   draws=len(draws), valid=count, valid_rate=count/len(draws),
                   unique_valid=len({x["smiles"] for x in draws if x["valid"]}),
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
