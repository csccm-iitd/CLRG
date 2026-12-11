#!/usr/bin/env python3
"""Data for the head-space figures (CIFAR d=64, mode-split clients, three clients per conflict level).

fig9: K-metric distances between all client heads across shared-parameter levels rho in {0, .25, .5, .75, 1}, embedded
      in 2-D by classical MDS.
fig10: class 0 projected on the plane of its three mode centroids: data, the weight average, the mixture, the pooled model.
Arrays go to results/headspace.npz (read by plots/figure_headspace.py); summary numbers go through record().
"""
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base")); sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tools"))
from merge_eval import load_gen, gen_samples  # noqa: E402
from collect_results import eps_for, AE  # noqa: E402
from mixture_aggregation import mixture_samples  # noqa: E402
from record import record  # noqa: E402

DEV = torch.device("cuda")
S = ROOT / "outputs/selection"
RUNS = {0.0: "modesplit", 0.25: "modesplit_rho0.25", 0.5: "modesplit_rho0.5", 0.75: "modesplit_rho0.75", 1.0: "modesplit_iidnull"}


@torch.no_grad()
def kdist_all(gens, nc, d, seed=7, n=4000):
    """Pairwise K-metric distance between heads: sqrt(mean_c tr[(W_i - W_j) K_c (W_i - W_j)^T]), K_c = E[phi phi^T]."""
    e = torch.randn(n, d, generator=torch.Generator().manual_seed(seed)).to(DEV)
    K = [(lambda ph: ph.T @ ph / n)(gens[0].phi(e, torch.full((n,), c, dtype=torch.long, device=DEV))) for c in range(nc)]
    N = len(gens); D = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            d2 = sum(float(torch.einsum("ij,jk,ik->", gens[i].W[c] - gens[j].W[c], K[c], gens[i].W[c] - gens[j].W[c])) for c in range(nc))
            D[i, j] = D[j, i] = np.sqrt(d2 / nc)
    return D


def cmds(D):
    """Classical MDS to 2-D, with the sign of each axis fixed so the embedding is deterministic."""
    n = len(D); J = np.eye(n) - 1 / n
    w, V = np.linalg.eigh(-0.5 * J @ (D ** 2) @ J)
    idx = np.argsort(w)[::-1][:2]
    X = V[:, idx] * np.sqrt(np.maximum(w[idx], 0))
    return X * np.sign(X[np.argmax(np.abs(X), 0), range(2)])


def main():
    tz, ty, eps = eps_for(AE["d64"])
    nc, d = int(ty.max()) + 1, tz.shape[1]
    gens, rho, mode = [], [], []
    for r, run in RUNS.items():
        for m in range(3):
            gens.append(load_gen(S / run / f"client_{m}" / "ckpt_final.pt", DEV)[0]); rho.append(r); mode.append(m)
    D = kdist_all(gens, nc, d); X = cmds(D); rho, mode = np.array(rho), np.array(mode)
    for r in RUNS:
        sel = np.where(rho == r)[0]
        record("headspace", f"rho{r:.2f}", kdist_within_level=D[np.ix_(sel, sel)][np.triu_indices(3, 1)].mean())

    tm, tm_tr = np.load(AE["d64"] / "test_modes.npy"), np.load(AE["d64"] / "train_modes.npy")
    wts = np.array([(tm_tr == m).sum() for m in range(3)], float)
    cl = [load_gen(S / "modesplit" / f"client_{m}" / "ckpt_final.pt", DEV)[0] for m in range(3)]
    pooled = load_gen(S / "modesplit/pooled/ckpt_final.pt", DEV)[0]
    work = load_gen(S / "modesplit/client_0/ckpt_final.pt", DEV)[0]
    Ws = torch.stack([g.W.data for g in cl]); w = torch.tensor(wts / wts.sum(), device=Ws.device, dtype=Ws.dtype)
    work.W.data.copy_((Ws * w[:, None, None, None]).sum(0))
    c = 0; Xc, Mc = tz[ty == c], tm[ty == c]; mu = Xc.mean(0)
    cent = np.stack([Xc[Mc == m].mean(0) for m in range(3)])
    U = np.linalg.qr(np.stack([cent[1] - cent[0], cent[2] - cent[0]]).T)[0].T
    proj = lambda z: (z - mu) @ U.T
    with torch.no_grad():
        P = {"avg": proj(gen_samples(work, eps)[c].cpu().numpy()[:400]), "mix": proj(mixture_samples(cl, wts, eps)[c].cpu().numpy()[:400]),
             "pool": proj(gen_samples(pooled, eps)[c].cpu().numpy()[:400])}
    for k, v in P.items():
        record("headspace", f"anatomy/{k}", spread=float(np.linalg.norm(v - v.mean(0), axis=1).mean()))
    np.savez(ROOT / "results" / "headspace.npz", X=X, rho=rho, mode=mode, data=proj(Xc), dmode=Mc, **P)
    print("wrote results/headspace.npz", X.shape)


if __name__ == "__main__":
    main()
