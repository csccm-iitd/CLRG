#!/usr/bin/env python3
"""Diversity floor check on real generators: spread kept by the weight average vs the floor sqrt(law) - Delta, where Delta is the
RMS distance between the weight average and the output average, in units of the member sd (images at 64 px, n=1000, psi=1).
Writes results/floor_real.json. Groups as in sg2_indep_merge.py."""
import itertools, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sg2_indep_merge import load, NAMES, average, sample
n = 1000; z = torch.randn(n, 512, generator=torch.Generator().manual_seed(0)).to("cuda")
G = {k: load(p) for k, p in NAMES.items()}
ctr = lambda x: (lambda v: v - v.mean(0))(F.avg_pool2d(x, 4).reshape(n, -1).double())
C = {k: ctr(sample(g, z)) for k, g in G.items()}
for grp in ("AB", "AD", "ADCE"):
    M = [C[k] for k in grp]; v = np.mean([float((m ** 2).mean()) for m in M]); k = len(M)
    rho = float(np.mean([float((a * b).mean() / ((a ** 2).mean() * (b ** 2).mean()).sqrt()) for a, b in itertools.combinations(M, 2)]))
    A = ctr(sample(average([G[g] for g in grp]), z)); fun = sum(M) / k
    rec = {"group": grp, "rho": rho, "law": (1 + (k - 1) * rho) / k, "gap": float(((A - fun) ** 2).mean().sqrt()) / v ** .5, "kept_sd": (float((A ** 2).mean()) / v) ** .5}
    rec["floor"] = rec["law"] ** .5 - rec["gap"]; record("floor_real", grp, rho=rho, law=rec["law"], gap=rec["gap"], kept_sd=rec["kept_sd"], floor=rec["floor"]); print(json.dumps(rec), flush=True)
