"""Average-vs-mixture decisions under continuous, overlapping heterogeneity.

Three clients per setting; rho blends each client's own mode with the others' (make_modes.py):
rho=0 is the clean mode split, rho=1 is IID. All arms use shared moments; 3 replicates each.
For every replicate:
  * K-distance matrix of the client heads (data-free, hybrid_adaptive_eval.kdist_matrix);
  * operators: average all, mixture of all, and the operator each rule picks;
  * rules: largest-gap cut (paper) and the noise-floor rule (average clients whose K-distance is
    within (1 + margin) x the IID-null K-distance, Prop. 1; leave-one-out over the IID-null replicates,
    margin fixed at 0.5 before running);
  * quality: per-class EMD to held-out latents, mode-mass entropy (true test value printed), variance.
The oracle is the better of average-all and mixture-all by EMD; regret = rule EMD - oracle EMD.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import load_gen, gen_samples, emd_quality  # noqa: E402
from collect_results import eps_for, AE  # noqa: E402
from modesplit_coverage import mode_centroids, entropy  # noqa: E402
from mixture_aggregation import mixture_samples  # noqa: E402
from hybrid_adaptive_eval import kdist_matrix, gap_cut_clusters  # noqa: E402
DEV = torch.device("cuda")
R = ROOT / "outputs/selection/appendix"
SETTINGS = [("0 (mode split)", "modesplit_shared_rep{}"), ("0.25", "rho0.25_shared_rep{}"),
            ("0.5", "rho0.5_shared_rep{}"), ("0.75", "rho0.75_shared_rep{}"), ("1 (IID)", "iidnull_shared_rep{}")]
MARGIN = 0.5


def mode_ent(s, tz, ty, tm, cent, nc, M):
    e = []
    for c in range(nc):
        asg = torch.cdist(s[c], torch.from_numpy(cent[c]).float().to(DEV)).argmin(1).cpu().numpy()
        h = np.bincount(asg, minlength=M).astype(float); e.append(entropy(h / h.sum()))
    return float(np.mean(e))


def operator(gens, lab, eps):
    """Average heads within each cluster, mix (equal client weights) across clusters."""
    reps, w = [], []
    for cl in sorted(set(lab)):
        idx = np.where(lab == cl)[0]
        g = load_gen(gens[idx[0]][1], DEV)[0]
        g.W.data.copy_(torch.stack([gens[i][0].W.data for i in idx]).mean(0)); reps.append(g); w.append(len(idx))
    return gen_samples(reps[0], eps) if len(reps) == 1 else mixture_samples(reps, np.array(w, float), eps)


def floor_clusters(D, tau):
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    if D.max() <= tau:
        return np.zeros(len(D), int)
    return fcluster(linkage(squareform(D), method="average"), t=tau, criterion="distance") - 1


def main():
    ae = AE["d64"]; tz, ty, eps = eps_for(ae)
    tm = np.load(ae / "test_modes.npy"); M = int(tm.max()) + 1; nc = int(ty.max()) + 1; d = tz.shape[1]
    cent = mode_centroids(tz, ty, tm, nc, M)
    true_ent = np.mean([entropy(np.bincount(tm[ty == c], minlength=M) / (ty == c).sum()) for c in range(nc)])
    print(f"true mode-mass entropy {true_ent:.3f}; margin {MARGIN}")
    load = lambda run: [(load_gen(R / run / f"client_{i}/ckpt_final.pt", DEV)[0],
                         R / run / f"client_{i}/ckpt_final.pt") for i in range(3)]
    iid_floor = []
    for r in range(3):
        D = kdist_matrix([g for g, _ in load(SETTINGS[-1][1].format(r))], nc, d)
        iid_floor.append(D[np.triu_indices(3, 1)].mean())
    print("IID-null mean K-distance per replicate:", " ".join(f"{x:.3f}" for x in iid_floor))
    hdr = f"{'rho':16s} {'rep':>3s} {'maxD/floor':>10s} | {'avg EMD':>7s} {'ent':>5s} | {'mix EMD':>7s} {'ent':>5s} | " \
          f"{'gap: k':>6s} {'EMD':>6s} | {'floor: k':>8s} {'EMD':>6s} | oracle"
    print(hdr)
    tot = {"gap": [], "floor": []}
    for name, pat in SETTINGS:
        for r in range(3):
            gens = load(pat.format(r)); D = kdist_matrix([g for g, _ in gens], nc, d)
            tau = (1 + MARGIN) * np.mean([f for j, f in enumerate(iid_floor) if not (pat.startswith("iid") and j == r)])
            with torch.no_grad():
                sa = operator(gens, np.zeros(3, int), eps); sm = operator(gens, np.arange(3), eps)
                q = {"avg": (emd_quality(sa, tz, ty), mode_ent(sa, tz, ty, tm, cent, nc, M)),
                     "mix": (emd_quality(sm, tz, ty), mode_ent(sm, tz, ty, tm, cent, nc, M))}
                lg, _ = gap_cut_clusters(D); lf = floor_clusters(D, tau)
                eg = emd_quality(operator(gens, lg, eps), tz, ty); ef = emd_quality(operator(gens, lf, eps), tz, ty)
            orc = min(q["avg"][0], q["mix"][0]); best = "avg" if q["avg"][0] <= q["mix"][0] else "mix"
            tot["gap"].append(eg - orc); tot["floor"].append(ef - orc)
            print(f"{name:16s} {r:>3d} {D.max() / (tau / (1 + MARGIN)):>10.2f} | {q['avg'][0]:7.2f} {q['avg'][1]:5.2f} | "
                  f"{q['mix'][0]:7.2f} {q['mix'][1]:5.2f} | {len(set(lg)):>6d} {eg:6.2f} | {len(set(lf)):>8d} {ef:6.2f} | {best}",
                  flush=True)
    for k, v in tot.items():
        record("overlap_rule", k, mean_regret=np.mean(v), max_regret=np.max(v))
        print(f"{k:5s} rule: mean regret {np.mean(v):+.3f} EMD, max {np.max(v):+.3f}, "
              f"within 0.1 of oracle in {np.mean(np.array(v) <= 0.1) * 100:.0f}% of 15 cases")


if __name__ == "__main__":
    main()
