"""Figure 6 data: the shared-parameter conflict sweep."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import load_gen, gen_samples, emd_quality, variance_ratio  # noqa
from collect_results import eps_for, AE  # noqa
from modesplit_coverage import mode_centroids, entropy  # noqa
from mixture_aggregation import mixture_samples  # noqa
from hybrid_adaptive_eval import kdist_matrix  # noqa
DEV = torch.device("cuda")

RUNS = {0.0: "modesplit/client_{m}", 0.25: "modesplit_rho0.25/client_{m}",
        0.5: "modesplit_rho0.5/client_{m}", 0.75: "modesplit_rho0.75/client_{m}",
        1.0: "modesplit_iidnull/client_{m}"}


def mode_entropy_of(s, tz, ty, tm, cent, nc, M):
    ents = np.zeros(nc)
    for c in range(nc):
        gc = s[c].to(DEV)
        cc = torch.from_numpy(cent[c]).float().to(DEV)
        asg = torch.cdist(gc, cc).argmin(1).cpu().numpy()
        h = np.bincount(asg, minlength=M).astype(float); h /= h.sum()
        ents[c] = entropy(h)
    return float(ents.mean())


def main():
    tz, ty, eps = eps_for(AE["d64"])
    tm = np.load(AE["d64"] / "test_modes.npy"); M = int(tm.max()) + 1
    tm_tr = np.load(AE["d64"] / "train_modes.npy")
    nc = int(ty.max()) + 1; d = tz.shape[1]
    cent = mode_centroids(tz, ty, tm, nc, M)
    wts = np.array([(tm_tr == m).sum() for m in range(M)], float)
    pooled = load_gen(ROOT / "outputs/selection/modesplit/pooled/ckpt_final.pt", DEV)[0]
    ps = gen_samples(pooled, eps)
    pe, pE = mode_entropy_of(ps, tz, ty, tm, cent, nc, M), emd_quality(ps, tz, ty)
    print(f"pooled: entropy {pe:.3f} EMD {pE:.2f}   (true test entropy "
          f"{np.mean([entropy(np.bincount(tm[ty==c],minlength=M)/(ty==c).sum()) for c in range(nc)]):.3f})")
    print(f"{'rho':>5} {'avg-ent':>8} {'mix-ent':>8} {'avg-EMD':>8} {'mix-EMD':>8} "
          f"{'avg-var':>8} {'K-dist':>8}")
    rows = []
    for rho in sorted(RUNS):
        gens = [load_gen(ROOT / "outputs/selection" / RUNS[rho].format(m=m) / "ckpt_final.pt",
                         DEV)[0] for m in range(M)]
        D = kdist_matrix(gens, nc, d)
        kd = float(D[np.triu_indices(M, 1)].mean())
        Ws = torch.stack([g.W.data for g in gens])
        w = torch.tensor(wts / wts.sum(), device=Ws.device, dtype=Ws.dtype)
        work = load_gen(ROOT / "outputs/selection" / RUNS[rho].format(m=0) / "ckpt_final.pt", DEV)[0]
        work.W.data.copy_((Ws * w[:, None, None, None]).sum(0))
        sa = gen_samples(work, eps)
        sm = mixture_samples(gens, wts, eps)
        row = (rho, mode_entropy_of(sa, tz, ty, tm, cent, nc, M),
               mode_entropy_of(sm, tz, ty, tm, cent, nc, M),
               emd_quality(sa, tz, ty), emd_quality(sm, tz, ty),
               variance_ratio(sa, tz, ty), kd)
        rows.append(row)
        print(f"{row[0]:5.2f} {row[1]:8.3f} {row[2]:8.3f} {row[3]:8.2f} {row[4]:8.2f} "
              f"{row[5]:8.2f} {row[6]:8.3f}")
    for row in rows:
        record("phase_diagram", f"rho{row[0]:.2f}", avg_ent=row[1], mix_ent=row[2], avg_emd=row[3], mix_emd=row[4], kdist=row[6])
    record("phase_diagram", "pooled", ent=pe, emd=pE)


if __name__ == "__main__":
    main()
