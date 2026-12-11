#!/usr/bin/env python3
"""How much of what the members LEARNED survives weight averaging? Head = output minus the shared Bures reference.
Compares a nonlinear residual MLP on the shared reference (independent hidden init) with the CLRG linear head, CIFAR d=128,
4 members, all 8-choose-4 subsets capped at 12 (seeded). Reports head energy, rho_head, the law (1+3 rho_head)/4 and the
energy of the averaged model's head relative to the members' heads. Usage: head_survival.py RUN [RUN ...]"""
import glob, itertools, random, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
sys.path.insert(0, "references/base"); sys.path.insert(0, "experiments/selection")
from merge_eval import load_gen, avg_state
c = lambda x: x - x.mean(1, keepdim=True)
for run in sys.argv[1:]:
    fs = sorted(glob.glob(f"outputs/selection/{run}/refdi_ds*/ckpt_final.pt")); N = len(fs)
    gs = [load_gen(f, "cuda")[0] for f in fs]; d = gs[0].ref_mu.shape[1]
    eps = torch.randn(10, 1000, d, generator=torch.Generator().manual_seed(5)).cuda(); O = torch.ones(1000).cuda()
    f = lambda g: torch.stack([g(eps[k], torch.full((1000,), k).cuda(), O) for k in range(10)]).double()
    with torch.no_grad():
        R = torch.stack([gs[0].ref_mu[k] + eps[k] @ gs[0].ref_A[k].T for k in range(10)]).double()
        H = [f(g) - R for g in gs]
        subs = list(itertools.combinations(range(N), 4)); random.Random(0).shuffle(subs); keep, law, rh, raw = [], [], [], []
        avg = load_gen(fs[0], "cuda")[0]
        for s in subs[:12]:
            avg.load_state_dict(avg_state([{k: v.clone() for k, v in gs[i].state_dict().items()} for i in s]))
            Ha = f(avg) - R; v = np.mean([float(c(H[i]).pow(2).mean()) for i in s])
            r = np.mean([float((c(H[p]) * c(H[q])).mean() / (c(H[p]).pow(2).mean() * c(H[q]).pow(2).mean()).sqrt()) for p, q in itertools.combinations(s, 2)])
            raw.append(float(Ha.pow(2).mean()) / np.mean([float(H[i].pow(2).mean()) for i in s]))
            keep.append(float(c(Ha).pow(2).mean()) / v); law.append((1 + 3 * r) / 4); rh.append(r)
    record("head_survival", run, rho_head=np.mean(rh), law=np.mean(law), kept=np.mean(keep), kept_uncentred=np.mean(raw))
    print(f"{run:24s} N={N} subsets={len(keep)} rho_head {np.mean(rh):.3f} law {np.mean(law):.3f} kept {np.mean(keep):.4f} ± {np.std(keep):.4f} | uncentred kept {np.mean(raw):.4f}", flush=True)
