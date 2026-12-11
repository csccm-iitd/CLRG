"""Table 7: one-round non-IID federated learning with disjoint-class clients."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_eval import load_gen, gen_samples, variance_ratio  # noqa: E402


def per_class_emd(g, eps, test_z, test_y):
    import ot
    s = gen_samples(g, eps)
    out = []
    for c in range(eps.shape[0]):
        a = s[c].cpu().numpy().astype(np.float64); b = test_z[test_y == c][:500].astype(np.float64)
        out.append(ot.emd2(np.ones(len(a)) / len(a), np.ones(len(b)) / len(b), ot.dist(a, b)))
    return np.array(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True, help="dir with client_{j}/ckpt_final.pt")
    p.add_argument("--pooled", type=Path, required=True, help="pooled model ckpt")
    p.add_argument("--ae-dir", type=Path, required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--counts", type=Path, default=None, help="npy [k, nc] of n_{i,c}; default disjoint")
    p.add_argument("--cov-tol", type=float, default=1.25)
    args = p.parse_args()
    dev = torch.device("cuda")
    test_z, test_y = np.load(args.ae_dir / "test_latents.npy"), np.load(args.ae_dir / "test_labels.npy")
    nc = int(test_y.max()) + 1
    epsg = torch.Generator().manual_seed(4242)

    clients = [load_gen(args.run_dir / f"client_{j}" / "ckpt_final.pt", dev)[0] for j in range(args.k)]
    dim = clients[0].W.shape[1]
    eps = torch.randn(nc, 500, dim, generator=epsg).to(dev)
    pooled = load_gen(args.pooled, dev)[0]

    # ownership counts n_{i,c}: default = disjoint contiguous pairs
    if args.counts and args.counts.exists():
        counts = np.load(args.counts)
    else:
        counts = np.zeros((args.k, nc))
        per = nc // args.k
        for j in range(args.k):
            counts[j, j * per:(j + 1) * per] = 1.0
    counts_t = torch.from_numpy(counts).float().to(dev)

    # per-client per-class EMD (each client on ALL classes)
    cli_emd = np.stack([per_class_emd(g, eps, test_z, test_y) for g in clients])  # [k, nc]

    merged = load_gen(args.run_dir / "client_0" / "ckpt_final.pt", dev)[0]
    Ws = torch.stack([c.W for c in clients])  # [k, nc, d, fw]

    def eval_merge(W):
        merged.W.data.copy_(W)
        return per_class_emd(merged, eps, test_z, test_y), variance_ratio(gen_samples(merged, eps), test_z, test_y)

    # count-weighted per-class merge
    wsum = counts_t.sum(0).clamp_min(1e-9)                          # [nc]
    W_cw = (counts_t[:, :, None, None] * Ws).sum(0) / wsum[:, None, None]
    cw_emd, cw_var = eval_merge(W_cw)
    # uniform-average ablation
    W_un = Ws.mean(0)
    un_emd, un_var = eval_merge(W_un)
    # pooled upper bound
    pool_emd = per_class_emd(pooled, eps, test_z, test_y)
    # reference-alone per-class (the free null; W=0). Separates the RESIDUAL signal.
    ref_g = load_gen(args.run_dir / "client_0" / "ckpt_final.pt", dev)[0]
    ref_g.W.data.zero_()
    ref_emd = per_class_emd(ref_g, eps, test_z, test_y)

    def resid_ret(e):  # per-class residual retention vs pooled improvement, averaged
        denom = ref_emd - pool_emd
        r = np.where(np.abs(denom) > 1e-6, (ref_emd - e) / np.where(np.abs(denom) > 1e-6, denom, 1), np.nan)
        return float(np.nanmean(r))

    print(f"NON-IID one-round federated: k={args.k}, {nc} classes, disjoint ownership")
    print(f"{'method':22s} {'meanEMD':>8s} {'coverage':>8s} {'resid-ret':>9s} {'var':>5s}")
    def cov(e): return float(np.mean(e < args.cov_tol * pool_emd))
    print(f"{'reference-only (W=0)':22s} {ref_emd.mean():8.3f} {cov(ref_emd):8.2f} {'0%':>9s}   -")
    print(f"{'pooled (upper bound)':22s} {pool_emd.mean():8.3f} {'1.00':>8s} {'100%':>9s}   -")
    print(f"{'best single client':22s} {cli_emd.mean(1).min():8.3f} "
          f"{cov(cli_emd[np.argmin(cli_emd.mean(1))]):8.2f} {resid_ret(cli_emd[np.argmin(cli_emd.mean(1))]):8.0%}   -")
    print(f"{'uniform-avg (ablation)':22s} {un_emd.mean():8.3f} {cov(un_emd):8.2f} {resid_ret(un_emd):8.0%} {un_var:5.2f}")
    print(f"{'count-weighted MERGE':22s} {cw_emd.mean():8.3f} {cov(cw_emd):8.2f} {resid_ret(cw_emd):8.0%} {cw_var:5.2f}")
    print("\nper-class EMD  ref: " + " ".join(f"{ref_emd[c]:.1f}" for c in range(nc)))
    print("per-class EMD  cw : " + " ".join(f"{cw_emd[c]:.1f}" for c in range(nc)))
    print("per-class EMD pool: " + " ".join(f"{pool_emd[c]:.1f}" for c in range(nc)))
    print("\nresid-ret = fraction of pooled's improvement-over-reference recovered. "
          "Pre-reg: count-weighted ~100%, uniform ~1/k, single ~0 (reference on unowned).")


if __name__ == "__main__":
    main()
