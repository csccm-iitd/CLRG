"""Table 15: Var(mean_i f_i)/mean_i Var(f_i) = (1+(k-1)rho_bar)/k."""
from __future__ import annotations
import argparse, itertools, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import load_gen, gen_samples, avg_state  # noqa: E402
DEV = torch.device("cuda")
FFHQ_AE = ROOT / "outputs/selection/ffhq/ae_d256/current"
CIFAR_AE = ROOT / "outputs/selection/cifar/ae_d64/current"


def _flat(s):
    """[nc, n, d] samples -> [nc*n, d] float64 on cpu."""
    return s.reshape(-1, s.shape[-1]).double()


def var_of(x):
    """total output variance: mean over dims of the per-dim sample variance."""
    return float(x.var(0, unbiased=False).mean())


def corr_of(x, y):
    """rho_ij = pooled Cov(f_i, f_j) / sqrt(V_i V_j) (not mean per-dim Pearson,
    so that (1+(k-1)rho_bar)/k is an exact decomposition)."""
    xc, yc = x - x.mean(0), y - y.mean(0)
    cov = float((xc * yc).mean(0).mean())
    return cov / (var_of(x) * var_of(y)) ** 0.5


@torch.no_grad()
def arm_law(paths, eps, k=4, max_sub=None):
    gens = [load_gen(p, DEV)[0] for p in paths]
    N = len(gens)
    outs = [_flat(gen_samples(g, eps)) for g in gens]
    sds = [{kk: v.clone() for kk, v in g.state_dict().items()} for g in gens]
    work = load_gen(paths[0], DEV)[0]
    V = np.array([var_of(o) for o in outs])
    rho_all = np.array([corr_of(outs[i], outs[j]) for i, j in itertools.combinations(range(N), 2)])

    subs = list(itertools.combinations(range(N), min(k, N)))
    if max_sub:
        subs = subs[:max_sub]
    pred, meas, wmeas, gap = [], [], [], []
    for idx in subs:
        kk = len(idx)
        rb = np.mean([corr_of(outs[i], outs[j]) for i, j in itertools.combinations(idx, 2)])
        pred.append((1 + (kk - 1) * rb) / kk)
        fa = torch.stack([outs[i] for i in idx]).mean(0)
        meas.append(var_of(fa) / V[list(idx)].mean())
        work.load_state_dict(avg_state([sds[i] for i in idx]))
        wa = _flat(gen_samples(work, eps))
        wmeas.append(var_of(wa) / V[list(idx)].mean())
        gap.append(float((fa - wa).abs().max()))
    st = lambda a: (float(np.mean(a)), float(np.std(a)))
    return dict(N=N, k=min(k, N), nsub=len(subs), npair=len(rho_all),
                rho=st(rho_all), pred=st(pred), meas=st(meas), wmeas=st(wmeas),
                gap=float(np.mean(gap)))


def report(title, arms, eps, k=4):
    print(f"\n{title}   (k={k}; rho_bar +/- over model pairs, variances +/- over k-subsets)")
    print(f"{'arm':28s} {'N':>2s} {'measured rho_bar':>18s} {'predicted rel-var':>19s} "
          f"{'measured rel-var':>18s} | {'WEIGHT-avg rel-var':>19s} {'|fn-wt|max':>11s}")
    f3 = lambda t: f"{t[0]:+.3f}±{t[1]:.3f}"
    for lab, paths in arms:
        paths = [p for p in paths if p.exists()]
        if len(paths) < 2:
            print(f"{lab:28s}  -- missing checkpoints --"); continue
        r = arm_law(paths, eps, k)
        record("theorem_law", f"{title.split()[0]}/{lab}/k{k}", rho=r["rho"][0], pred=r["pred"][0], meas=r["meas"][0], wmeas=r["wmeas"][0], gap=r["gap"])
        print(f"{lab:28s} {r['N']:>2d} {f3(r['rho']):>18s} {r['pred'][0]:>12.3f}±{r['pred'][1]:.3f} "
              f"{r['meas'][0]:>11.3f}±{r['meas'][1]:.3f} | {r['wmeas'][0]:>12.3f}±{r['wmeas'][1]:.3f} "
              f"{r['gap']:>11.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar", action="store_true", help="also run the CIFAR d=64 companion")
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    print("THEOREM 0' — collapse-bagging law:  Var(mean_i f_i)/mean_i Var(f_i) = (1+(k-1)rho_bar)/k")
    print("relative variance is w.r.t. the MEMBERS (not real data): 1/k = uncorrelated, 1 = perfect bagging")

    tz = np.load(FFHQ_AE / "test_latents.npy")
    eps = torch.randn(1, args.n, tz.shape[1], generator=torch.Generator().manual_seed(4242)).to(DEV)
    S = ROOT / "outputs/selection"
    report("FFHQ d=256 (unconditional)", [
        ("std MLP independent-init", [S / f"merge_ffhq_std/refdi_ds{i}/ckpt_final.pt" for i in range(5)]),
        ("std MLP shared-init", [S / f"ffhq_stdsh/rep{i}/ckpt_final.pt" for i in range(5)]),
        ("CLRG (ours)", [S / f"merge_ffhq_clrg/refdi_ds{i}/ckpt_final.pt" for i in range(5)]),
    ], eps)

    if args.cifar:
        ty = np.load(CIFAR_AE / "test_labels.npy"); tzc = np.load(CIFAR_AE / "test_latents.npy")
        nc = int(ty.max()) + 1
        epsc = torch.randn(nc, 500, tzc.shape[1],
                           generator=torch.Generator().manual_seed(4242)).to(DEV)
        report("CIFAR d=64 (class-conditional)", [
            ("std MLP independent-init", [S / f"seed_mlp64/refdi_ds{i}/ckpt_final.pt" for i in range(8)]),
            ("shared FULL init", [S / f"sharedinit_mlp64/refdi_ds{i}/ckpt_final.pt" for i in range(8)]),
            ("trained-hidden Bures", [S / f"merge_bures64th/refdi_ds{i}/ckpt_final.pt" for i in range(8)]),
            ("CLRG (ours)", [S / f"merge_clrg64pc_w2048/refdi_ds{i}/ckpt_final.pt" for i in range(8)]),
        ], epsc)


if __name__ == "__main__":
    main()
