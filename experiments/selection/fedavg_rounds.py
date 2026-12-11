#!/usr/bin/env python3
"""Multi-round FedAvg baseline for the class-disjoint federation (Fig. 4): 5 clients own class pairs (d=64, CLRG, paper flags).
Round 1 is the one-round federation itself (fed_noniid_clrg, fed_r2, fed_r3). Each later round merges the previous round's
clients (each class's head from its owner) and every client continues from that merged model on its own classes for another
4000 steps. After the last round the merged model is evaluated like the one-round merge (residual retention vs pooled).
Usage: fedavg_rounds.py [--rounds 3] [--gpus 0 1 2 3]
"""
import argparse, subprocess, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base")); sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tools"))
from collect_results import federated_stats, AE  # noqa: E402
from record import record  # noqa: E402

S = ROOT / "outputs/selection"; REPS = ["fed_noniid_clrg", "fed_r2", "fed_r3"]; K, NC = 5, 10
FLAGS = ["--device", "cuda", "--steps", "4000", "--hidden-dim", "256", "--num-layers", "3", "--feat-width", "2048",
         "--ae-dir", str(AE["d64"]), "--generator", "clrg", "--feat-seed", "0"]


def merge(client_dirs, out):
    """Count-weighted merge for disjoint owners: class c's head comes from client c // (NC // K)."""
    cl = [torch.load(d / "ckpt_final.pt", map_location="cpu", weights_only=False) for d in client_dirs]
    sd = {k: v.clone() for k, v in cl[0]["model"].items()}
    for c in range(NC):
        sd["W"][c] = cl[c // (NC // K)]["model"]["W"][c]
    out.mkdir(parents=True, exist_ok=True); torch.save({"model": sd, "args": cl[0]["args"]}, out / "ckpt_final.pt")
    return out / "ckpt_final.pt"


def main():
    p = argparse.ArgumentParser(); p.add_argument("--rounds", type=int, default=3); p.add_argument("--gpus", nargs="+", default=["0"])
    a = p.parse_args(); rows = []
    for r, rep in enumerate(REPS):
        prev = [S / rep / f"client_{j}" for j in range(K)]
        for rnd in range(2, a.rounds + 1):
            base = S / "fedavg" / rep / f"round{rnd}"
            init = merge(prev, base / "merged_in")
            procs = []
            for j in range(K):
                out = base / f"client_{j}"
                if not (out / "ckpt_final.pt").exists():
                    cmd = [sys.executable, str(Path(__file__).parent / "merge_mmd_train.py"), *FLAGS, "--own-classes", f"{2 * j},{2 * j + 1}",
                           "--data-seed", str(100 * rnd + 10 * r + j), "--init-ckpt", str(init), "--out-dir", str(out)]
                    env = {**__import__("os").environ, "CUDA_VISIBLE_DEVICES": a.gpus[j % len(a.gpus)]}
                    procs.append(subprocess.Popen(cmd, env=env, stdout=open(base / f"client_{j}.log", "w"), stderr=subprocess.STDOUT))
            for pr in procs:
                assert pr.wait() == 0, "client training failed; see the round's client_*.log"
            prev = [base / f"client_{j}" for j in range(K)]
        final = S / "fedavg" / rep / f"round{a.rounds}"
        pooled = final / "pooled"
        if not pooled.exists():
            pooled.symlink_to(S / rep / "pooled", target_is_directory=True)
        rows.append(federated_stats(final, AE["d64"]))
        print(f"{rep}: FedAvg {a.rounds} rounds retention {rows[-1]['cw']:.0f}%  (merge EMD {rows[-1]['cw_emd']:.2f}, pooled {rows[-1]['pooled_emd']:.2f})", flush=True)
    v = np.array([x["cw"] for x in rows])
    record("federated", f"FedAvg ({a.rounds} rounds)", ret=v.mean(), ret_sd=v.std())
    print(f"FedAvg ({a.rounds} rounds): {v.mean():.0f}% ± {v.std():.0f}%")


if __name__ == "__main__":
    main()
