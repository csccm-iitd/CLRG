#!/usr/bin/env python3
"""Disjoint-class clients: mean per-class EMD vs test latents and variance ratio, disjoint-class clients. Arms: reference, CLRG per-class merge,
nonlinear shared-init plain weight average, and the fair objection, a class-aware nonlinear merge (each class embedding row taken from
its owner, everything else averaged). Usage: head_disjoint_eval.py 64 | 128"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
sys.path.insert(0, "references/base"); sys.path.insert(0, "experiments/selection")
from merge_eval import load_gen, gen_samples, variance_ratio, avg_state
from federated_eval import per_class_emd
D = sys.argv[1] if len(sys.argv) > 1 else "64"
DEV = torch.device("cuda"); AE = Path(f"outputs/selection/cifar/ae_d{D}/current"); S = Path("outputs/selection")
tz, ty = np.load(AE / "test_latents.npy"), np.load(AE / "test_labels.npy")
CL = {"64": ["fed_noniid_clrg", "fed_r2", "fed_r3"], "128": [f"head_disjoint128/clrg/r{r}" for r in range(3)]}[D]
NL = {"64": "head_disjoint/r{}", "128": "head_disjoint128/nl/r{}"}[D]
for r, clrg in enumerate(CL):
    cl = [load_gen(S / clrg / f"client_{j}" / "ckpt_final.pt", DEV)[0] for j in range(5)]
    eps = torch.randn(10, 500, cl[0].W.shape[1], generator=torch.Generator().manual_seed(4242)).to(DEV)
    Ws = torch.stack([c.W for c in cl]); m = load_gen(S / clrg / "client_0" / "ckpt_final.pt", DEV)[0]
    with torch.no_grad():
        m.W.data.zero_(); ref = per_class_emd(m, eps, tz, ty).mean()
        for j in range(5):
            m.W.data[2 * j:2 * j + 2] = Ws[j, 2 * j:2 * j + 2]
    ce, cv = per_class_emd(m, eps, tz, ty).mean(), variance_ratio(gen_samples(m, eps), tz, ty)
    nl = [load_gen(S / NL.format(r) / f"client_{j}" / "ckpt_final.pt", DEV)[0] for j in range(5)]
    sds = [{k: v.clone() for k, v in g.state_dict().items()} for g in nl]
    a = load_gen(S / NL.format(r) / "client_0" / "ckpt_final.pt", DEV)[0]
    avg = avg_state(sds); a.load_state_dict(avg)
    ne, nv = per_class_emd(a, eps, tz, ty).mean(), variance_ratio(gen_samples(a, eps), tz, ty)
    ca = {k: v.clone() for k, v in avg.items()}
    for j in range(5):
        ca["class_emb.weight"][2 * j:2 * j + 2] = sds[j]["class_emb.weight"][2 * j:2 * j + 2]
    a.load_state_dict(ca)
    ae, av = per_class_emd(a, eps, tz, ty).mean(), variance_ratio(gen_samples(a, eps), tz, ty)
    own = np.mean([per_class_emd(g, eps, tz, ty)[2 * j:2 * j + 2].mean() for j, g in enumerate(nl)])
    record("head_disjoint", f"d{D}/rep{r}", ref=ref, clrg=ce, clrg_var=cv, nl_avg=ne, nl_var=nv, nl_class_aware=ae, nl_own=own)
    print(f"d{D} rep {r}: ref {ref:.3f} | CLRG {ce:.3f} var {cv:.3f} gain {ref - ce:.3f} | nl avg {ne:.3f} var {nv:.3f} gain {ref - ne:.3f} | nl class-aware {ae:.3f} var {av:.3f} gain {ref - ae:.3f} | nl own {own:.3f}", flush=True)
