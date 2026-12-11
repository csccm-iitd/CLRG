"""Mode-mass entropy and worst-mode coverage."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_eval import load_gen, gen_samples  # noqa
from collect_results import eps_for, AE  # noqa
DEV = torch.device("cuda")


def mode_centroids(tz, ty, tm, nc, M):
    C = np.zeros((nc, M, tz.shape[1]), np.float32)
    for c in range(nc):
        for m in range(M):
            C[c, m] = tz[(ty == c) & (tm == m)].mean(0)
    return C


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def analyze(name, g, eps, tz, ty, tm, cent, nc, M):
    s = gen_samples(g, eps)                       # [nc, n, d]
    per_mode_cov = np.full((nc, M), np.nan)
    coll = np.zeros(nc)
    mode_ent = np.zeros(nc)
    for c in range(nc):
        gc = s[c].to(DEV)                          # [n, d]
        cc = torch.from_numpy(cent[c]).float().to(DEV)  # [M, d]
        gmean = torch.from_numpy(tz[ty == c].mean(0)).float().to(DEV)
        # per-mode coverage: how close does gen get to each mode's test pts
        for m in range(M):
            pts = tz[(ty == c) & (tm == m)]
            if len(pts) == 0:
                continue
            P = torch.from_numpy(pts).float().to(DEV)
            per_mode_cov[c, m] = float(torch.cdist(P, gc).min(1).values.mean())
        # collapse ratio: gen spread vs data spread around class centroid
        gen_r = float((gc - gmean).norm(dim=1).mean())
        dat_r = float((torch.from_numpy(tz[ty == c]).float().to(DEV) - gmean).norm(dim=1).mean())
        coll[c] = gen_r / dat_r
        # mode-mass: assign gen samples to nearest mode centroid
        asg = torch.cdist(gc, cc).argmin(1).cpu().numpy()
        h = np.bincount(asg, minlength=M).astype(float); h /= h.sum()
        mode_ent[c] = entropy(h)
    mean_cov = np.nanmean(per_mode_cov)
    worst_cov = np.nanmean(np.nanmax(per_mode_cov, axis=1))   # worst (largest) per class
    print(f"  {name:30s} cov(mean) {mean_cov:6.3f}  cov(WORST) {worst_cov:6.3f}"
          f"  collapse {coll.mean():.3f}  mode-ent {mode_ent.mean():.3f}")
    return mean_cov, worst_cov, coll.mean(), mode_ent.mean()


def main():
    tz, ty, eps = eps_for(AE["d64"])
    tm = np.load(AE["d64"] / "test_modes.npy"); M = int(tm.max()) + 1
    nc = int(ty.max()) + 1
    cent = mode_centroids(tz, ty, tm, nc, M)
    # true mode-mass entropy from test set (reference for "balanced coverage")
    true_ent = np.mean([entropy(np.bincount(tm[ty == c], minlength=M) /
                                (ty == c).sum()) for c in range(nc)])
    print(f"Same-class mode heterogeneity: {M} clients/modes. max-entropy={np.log(M):.3f}, "
          f"true test mode-mass entropy={true_ent:.3f}")
    run = ROOT / "outputs/selection/modesplit"
    clients = [load_gen(run / f"client_{m}" / "ckpt_final.pt", DEV)[0] for m in range(M)]
    pooled = load_gen(run / "pooled" / "ckpt_final.pt", DEV)[0]
    Ws = torch.stack([c.W.data for c in clients])
    work = load_gen(run / "client_0" / "ckpt_final.pt", DEV)[0]

    for m in range(M):
        analyze(f"client {m} (mode {m} only)", clients[m], eps, tz, ty, tm, cent, nc, M)
    work.W.data.copy_(Ws.mean(0))
    analyze("count-weighted MERGE (1 round)", work, eps, tz, ty, tm, cent, nc, M)
    analyze("pooled (all modes, central)", pooled, eps, tz, ty, tm, cent, nc, M)
    print("\nRead: MERGE cov(WORST) >> pooled cov(WORST), or MERGE mode-ent << pooled,"
          " or MERGE collapse << pooled  =>  heads collapse modes (Theorem-0 boundary).")


if __name__ == "__main__":
    main()
