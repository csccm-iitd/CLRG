"""Table 13B: data-free clustering of client heads under the K-metric."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record as save_result  # noqa: E402
from merge_eval import load_gen, gen_samples, emd_quality, variance_ratio, avg_state  # noqa
from collect_results import eps_for, AE  # noqa
from modesplit_coverage import mode_centroids, entropy, analyze  # noqa
import modesplit_coverage as MC
from mixture_aggregation import mixture_samples, _Fixed  # noqa
DEV = torch.device("cuda")


def kdist_matrix(gens, nc, d, seed=7, n=4000):
    e = torch.randn(n, d, generator=torch.Generator().manual_seed(seed)).to(DEV)
    cvec = lambda c: torch.full((n,), c, dtype=torch.long, device=DEV)
    K = [None] * nc
    with torch.no_grad():
        for c in range(nc):
            ph = gens[0].phi(e, cvec(c))
            K[c] = (ph.T @ ph) / n
    D = np.zeros((len(gens), len(gens)))
    with torch.no_grad():
        for i in range(len(gens)):
            for j in range(i + 1, len(gens)):
                d2 = 0.0
                for c in range(nc):
                    dW = gens[i].W.data[c] - gens[j].W.data[c]
                    d2 += float(torch.einsum("ij,jk,ik->", dW, K[c], dW))
                D[i, j] = D[j, i] = np.sqrt(d2 / nc)
    return D


def gap_cut_clusters(D):
    """Agglomerative (average linkage) + cut at largest merge-distance gap. Data-free."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    Z = linkage(squareform(D), method="average")
    h = Z[:, 2]
    gaps = np.diff(h)
    cut = (h[np.argmax(gaps)] + h[np.argmax(gaps) + 1]) / 2 if len(h) > 1 else h[0] + 1
    lab = fcluster(Z, t=cut, criterion="distance") - 1
    return lab, cut


def flat_dist(sa, sb):
    return float(sum(((sa[k] - sb[k]) ** 2).sum() for k in sa) ** 0.5)


def main():
    tz, ty, eps = eps_for(AE["d64"])
    tm_te = np.load(AE["d64"] / "test_modes.npy")
    tm_tr = np.load(AE["d64"] / "train_modes.npy")
    M = int(tm_te.max()) + 1; nc = int(ty.max()) + 1; d = tz.shape[1]
    cent = mode_centroids(tz, ty, tm_te, nc, M)
    wts_mode = np.array([(tm_tr == m).sum() for m in range(M)], float)

    run = ROOT / "outputs/selection/modesplit_hybrid"
    names = [f"client_m{m}_h{h}" for m in range(M) for h in range(2)]
    gens = [load_gen(run / n / "ckpt_final.pt", DEV)[0] for n in names]
    true_mode = np.repeat(np.arange(M), 2)
    pooled = load_gen(ROOT / "outputs/selection/modesplit/pooled/ckpt_final.pt", DEV)[0]
    import merge_eval as ME
    orig = ME.gen_samples
    MC.gen_samples = lambda g, e: g.s if isinstance(g, _Fixed) else orig(g, e)

    # data-free clustering
    D = kdist_matrix(gens, nc, d)
    lab, cut = gap_cut_clusters(D)
    print("K-distance matrix (6 hybrid clients):")
    for i, r in enumerate(D):
        print("  " + " ".join(f"{x:5.2f}" for x in r) + f"   {names[i]} -> cluster {lab[i]}")
    ok = len(set(map(tuple, [tuple(lab[true_mode == m]) for m in range(M)]))) == M and \
        all(lab[2 * m] == lab[2 * m + 1] for m in range(M))
    print(f"gap-cut threshold {cut:.3f}; clusters == true modes: {ok}  [P1 {'PASS' if ok else 'FAIL'}]")

    # ---- aggregation arms ----
    def emd_var(s):
        return emd_quality(s, tz, ty), variance_ratio(s, tz, ty)

    print("\n=== Arms (6 clients, one round) ===")
    # pure average (Thm 0 collapse predicted)
    work = load_gen(run / names[0] / "ckpt_final.pt", DEV)[0]
    Ws = torch.stack([g.W.data for g in gens])
    w6 = np.array([wts_mode[m] / 2 for m in range(M) for _ in range(2)]); w6 /= w6.sum()
    work.W.data.copy_((Ws * torch.tensor(w6, device=Ws.device, dtype=Ws.dtype)[:, None, None, None]).sum(0))
    analyze("pure 6-AVERAGE", work, eps, tz, ty, tm_te, cent, nc, M)
    e1, v1 = emd_var(orig(work, eps)); save_result("hybrid", "average", emd=e1, var=v1); print(f"    EMD {e1:.2f} var {v1:.2f}")
    # pure mixture of 6
    mix6 = mixture_samples(gens, w6, eps)
    analyze("pure 6-MIXTURE", _Fixed(mix6), eps, tz, ty, tm_te, cent, nc, M)
    e2, v2 = emd_var(mix6); save_result("hybrid", "mixture6", emd=e2, var=v2); print(f"    EMD {e2:.2f} var {v2:.2f}")
    # ADAPTIVE: average within discovered clusters, mix across
    reps, rw = [], []
    for cl in sorted(set(lab)):
        idx = np.where(lab == cl)[0]
        g = load_gen(run / names[idx[0]] / "ckpt_final.pt", DEV)[0]
        cw = w6[idx] / w6[idx].sum()
        g.W.data.copy_((Ws[idx] * torch.tensor(cw, device=Ws.device, dtype=Ws.dtype)[:, None, None, None]).sum(0))
        reps.append(g); rw.append(w6[idx].sum())
    mixA = mixture_samples(reps, np.array(rw), eps)
    analyze("ADAPTIVE (avg-in, mix-across)", _Fixed(mixA), eps, tz, ty, tm_te, cent, nc, M)
    e3, v3 = emd_var(mixA); save_result("hybrid", "adaptive", emd=e3, var=v3); print(f"    EMD {e3:.2f} var {v3:.2f}")
    analyze("pooled (centralized)", pooled, eps, tz, ty, tm_te, cent, nc, M)
    e4, v4 = emd_var(orig(pooled, eps)); save_result("hybrid", "pooled", emd=e4, var=v4); print(f"    EMD {e4:.2f} var {v4:.2f}")
    # per-endpoint EMD for the denoising claim (P2): singles vs cluster-averaged
    singles = np.array([emd_quality(orig(g, eps), tz, ty) for g in gens])
    print(f"single half-clients EMD {singles.mean():.2f}±{singles.std():.2f}; "
          f"P2 adaptive {e3:.2f} vs 6-mixture {e2:.2f} [{'PASS' if e3 <= e2 else 'FAIL'}]")

    # ---- standard shared-init controls ----
    print("\n=== Standard shared-init MLP controls ===")
    sruns = [ROOT / f"outputs/selection/modesplit_std/client_{m}" for m in range(M)]
    sgens = [load_gen(p / "ckpt_final.pt", DEV)[0] for p in sruns]
    smix = mixture_samples(sgens, wts_mode, eps)
    analyze("std MIXTURE (3 clients)", _Fixed(smix), eps, tz, ty, tm_te, cent, nc, M)
    es, vs = emd_var(smix); print(f"    EMD {es:.2f} var {vs:.2f}   (compare: CLRG mixture)")
    swork = load_gen(sruns[0] / "ckpt_final.pt", DEV)[0]
    sds = [{k: v.clone() for k, v in g.state_dict().items()} for g in sgens]
    swork.load_state_dict(avg_state(sds))
    analyze("std AVERAGE (shared init)", swork, eps, tz, ty, tm_te, cent, nc, M)
    ea, va = emd_var(orig(swork, eps)); print(f"    EMD {ea:.2f} var {va:.2f}")
    # does a flat weight distance separate the modes for standard networks?
    snull = [load_gen(ROOT / f"outputs/selection/modesplit_std_iidnull/client_{m}/ckpt_final.pt", DEV)[0]
             for m in range(M)]
    fd_ms = [flat_dist(sds[i], sds[j]) for i in range(M) for j in range(i + 1, M)]
    snds = [{k: v.clone() for k, v in g.state_dict().items()} for g in snull]
    fd_ii = [flat_dist(snds[i], snds[j]) for i in range(M) for j in range(i + 1, M)]
    print(f"  std flat W-dist  modesplit {np.mean(fd_ms):.3f}±{np.std(fd_ms):.3f} "
          f"vs IIDnull {np.mean(fd_ii):.3f}±{np.std(fd_ii):.3f} "
          f"ratio {np.mean(fd_ms) / np.mean(fd_ii):.2f}x  (no identity guarantee either way)")


if __name__ == "__main__":
    main()
