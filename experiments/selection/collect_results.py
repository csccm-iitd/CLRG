"""Tables 1, 3, 4, 5, 7, 8, 10: seeded aggregates over models and k-subsets."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tools"))
from record import record  # noqa: E402
from merge_eval import (load_gen, gen_samples, emd_quality, variance_ratio,  # noqa
                        reference_samples, dataset_bures_samples, avg_state)
DEV = torch.device("cuda")
AE = {"d64": ROOT / "outputs/selection/cifar/ae_d64/current",
      "d128": ROOT / "outputs/selection/cifar/ae_d128/current",
      "mnist": ROOT / "outputs/mnist/ae_d6"}
_cache = {}


def eps_for(ae_dir):
    tz = np.load(ae_dir / "test_latents.npy"); ty = np.load(ae_dir / "test_labels.npy")
    nc, d = int(ty.max()) + 1, tz.shape[1]
    e = torch.randn(nc, 500, d, generator=torch.Generator().manual_seed(4242)).to(DEV)
    return tz, ty, e


def merge_stats(run, ae_dir, k=4, boot=25, arm="refdi"):
    """Return dict with endpoint/reference/merge EMD, retention, variance (mean±std)."""
    if not (ae_dir / "test_latents.npy").exists():
        return None
    tz, ty, eps = eps_for(ae_dir)
    paths = sorted((run).glob(f"{arm}_ds*/ckpt_final.pt"))
    gens = [load_gen(p, DEV)[0] for p in paths]
    n = len(gens)
    if n == 0:
        return None
    end = np.array([emd_quality(gen_samples(g, eps), tz, ty) for g in gens])
    ref_s = reference_samples(gens[0], eps)
    q_ref = emd_quality(ref_s if ref_s is not None else dataset_bures_samples(ae_dir, eps, DEV), tz, ty)
    sds = [{kk: v.clone() for kk, v in g.state_dict().items()} for g in gens]
    work = load_gen(paths[0], DEV)[0]
    rng = np.random.default_rng(0); rr, mm, vv = [], [], []
    kk = min(k, n)
    for _ in range(boot if n > kk else 1):
        idx = rng.choice(n, kk, replace=False)
        work.load_state_dict(avg_state([sds[i] for i in idx]))
        q = emd_quality(gen_samples(work, eps), tz, ty)
        mm.append(q); vv.append(variance_ratio(gen_samples(work, eps), tz, ty))
        rr.append((q_ref - q) / (q_ref - end[idx].mean()))
    return dict(n=n, k=kk, end=(end.mean(), end.std()), ref=q_ref,
                merge=(np.mean(mm), np.std(mm)), ret=(np.mean(rr) * 100, np.std(rr) * 100),
                var=(np.mean(vv), np.std(vv)))


def fmt(t, p=2):
    return f"{t[0]:.{p}f}±{t[1]:.{p}f}"


def map_distance(run, ae_dir, arm="refdi"):
    """D = mean_pairs E ||f_i(eps) - f_j(eps)|| / (sqrt(dim) * std(data)).

    RMS per-coordinate disagreement in units of the data std, so d=64 and d=128
    are comparable. Returns (mean, std, n_pairs, un-normalised Euclidean).
    """
    import itertools
    tz, ty, eps = eps_for(ae_dir)
    paths = sorted(Path(run).glob(f"{arm}_ds*/ckpt_final.pt"))
    outs = [gen_samples(load_gen(p, DEV)[0], eps) for p in paths]
    scale = float(torch.from_numpy(tz).std())
    dim = outs[0].shape[-1]
    raw = np.array([float((outs[i] - outs[j]).pow(2).sum(-1).sqrt().mean())
                    for i, j in itertools.combinations(range(len(outs)), 2)])
    D = raw / (scale * dim ** 0.5)
    return D.mean(), D.std(), len(D), raw.mean() / scale


def per_class_emd(g, eps, tz, ty):
    import ot
    s = gen_samples(g, eps)
    return np.array([ot.emd2(np.ones(500) / 500, np.ones(len(tz[ty == c][:500])) / len(tz[ty == c][:500]),
                             ot.dist(s[c].cpu().numpy().astype(np.float64), tz[ty == c][:500].astype(np.float64)))
                     for c in range(eps.shape[0])])


def federated_stats(rep, ae_dir, k=5):
    """residual-retention per method for one federated replication."""
    tz, ty, eps = eps_for(ae_dir)
    clients = [load_gen(rep / f"client_{j}" / "ckpt_final.pt", DEV)[0] for j in range(k)]
    pooled = load_gen(rep / "pooled" / "ckpt_final.pt", DEV)[0]
    merged = load_gen(rep / "client_0" / "ckpt_final.pt", DEV)[0]
    ref = load_gen(rep / "client_0" / "ckpt_final.pt", DEV)[0]; ref.W.data.zero_()
    pool = per_class_emd(pooled, eps, tz, ty); rfe = per_class_emd(ref, eps, tz, ty)
    cli = np.stack([per_class_emd(c, eps, tz, ty) for c in clients])
    nc = eps.shape[0]
    # count-weighted (disjoint -> owner's head) and uniform
    Wcw = merged.W.data.clone()
    for c in range(nc):
        Wcw[c] = clients[c // (nc // k)].W.data[c]
    merged.W.data.copy_(Wcw); cw = per_class_emd(merged, eps, tz, ty)
    merged.W.data.copy_(torch.stack([c.W.data for c in clients]).mean(0)); un = per_class_emd(merged, eps, tz, ty)
    # aggregate-then-ratio (well-conditioned; ratio of MEAN improvements, not mean of ratios)
    denom = rfe.mean() - pool.mean()
    rr = lambda e: float((rfe.mean() - e.mean()) / denom)
    return dict(single=rr(cli[cli.mean(1).argmin()]) * 100, uniform=rr(un) * 100,
                cw=rr(cw) * 100, pooled_emd=pool.mean(), cw_emd=cw.mean(),
                ref_emd=rfe.mean(), cw_percls_emd=cw.mean())


def main():
    print("#" * 70)
    S = "outputs/selection"
    # Table 3/5: retention by parameterization & dimension
    arms = [
        ("CIFAR d=64", "CLRG (ours)", f"{S}/merge_clrg64pc_w2048", "d64"),
        ("CIFAR d=64", "trained-hidden Bures", f"{S}/merge_bures64th", "d64"),
        ("CIFAR d=64", "standard MLP", f"{S}/seed_mlp64", "d64"),
        ("CIFAR d=128", "CLRG (ours)", f"{S}/merge_clrg128_w2048", "d128"),
        ("CIFAR d=128", "trained-hidden Bures", f"{S}/merge_mmd_bures128", "d128"),
        ("CIFAR d=128", "standard MLP", f"{S}/merge_mmd_mlp128", "d128"),
        ("MNIST d=6", "CLRG (ours)", f"{S}/merge_clrg_mnist", "mnist"),
    ]
    print("\n### TABLE: retention by parameterization / dimension (k=4, bootstrapped)\n")
    print(f"{'dataset':12s} {'method':22s} {'N':>2s} {'endpoint EMD':>14s} {'ref EMD':>8s} "
          f"{'merge EMD':>14s} {'retention%':>14s} {'var':>10s}")
    for ds, name, run, ae in arms:
        r = merge_stats(ROOT / run, AE[ae])
        if r is None:
            print(f"{ds:12s} {name:22s}  -- checkpoints or latents not found --"); continue
        record("retention", f"{ds}/{name}", n=r["n"], end=r["end"][0], end_sd=r["end"][1], ref=r["ref"], merge=r["merge"][0], merge_sd=r["merge"][1],
               ret=r["ret"][0], ret_sd=r["ret"][1], var=r["var"][0])
        print(f"{ds:12s} {name:22s} {r['n']:>2d} {fmt(r['end']):>14s} {r['ref']:>8.2f} "
              f"{fmt(r['merge']):>14s} {fmt(r['ret'],1):>16s} {fmt(r['var'],3):>12s}", flush=True)

    # Fig. A4: feature width (CLRG d=64, single-model endpoint EMD; trained-hidden network for context)
    print("\n### FIGURE A4: feature width (CLRG d=64, endpoint EMD)\n")
    for w in (512, 2048, 8192):
        r = merge_stats(ROOT / f"{S}/merge_clrg64pc_w{w}", AE["d64"])
        if r is None:
            print(f"  w={w}: not found"); continue
        record("width", f"w{w}", end=r["end"][0], end_sd=r["end"][1], merge=r["merge"][0], ref=r["ref"])
        print(f"  w={w:5d}  endpoint {fmt(r['end'])}  merge {fmt(r['merge'])}", flush=True)

    # Table 4: k-scaling (CLRG d=64, 16 models)
    print("\n### TABLE: k-scaling (CLRG d=64, 16 models, bootstrapped)\n")
    print(f"{'k':>3s} {'merge EMD':>14s} {'retention%':>14s} {'var':>10s}")
    for k in [2, 4, 8, 16]:
        r = merge_stats(ROOT / f"{S}/merge_clrg64pc_w2048", AE["d64"], k=k)
        record("kscaling", f"k{k}", merge=r["merge"][0], merge_sd=r["merge"][1], ret=r["ret"][0], var=r["var"][0], end=r["end"][0], end_sd=r["end"][1], ref=r["ref"])
        print(f"{k:>3d} {fmt(r['merge']):>14s} {fmt(r['ret'],1):>16s} {fmt(r['var'],3):>12s}", flush=True)

    # Table 8: ablation — what makes the merge work (all arms now N>=8 -> bootstrapped)
    print("\n### TABLE 8: ablation (d=64, k=4, bootstrapped subsets)\n")
    print(f"{'arm':34s} {'N':>2s} {'endpoint EMD':>14s} {'ref EMD':>8s} {'merge EMD':>14s} "
          f"{'retention%':>16s} {'var':>12s}")
    for name, run in [
        ("full CLRG (shared seed, Bures)", f"{S}/merge_clrg64pc_w2048"),
        ("diagonal reference", f"{S}/abl_diagref"),
        ("DIFFERENT feature seeds", f"{S}/abl_diffseed"),
        ("trained-hidden (nonlinear)", f"{S}/merge_bures64th"),
        ("nothing shared (plain MLP)", f"{S}/seed_mlp64"),
    ]:
        r = merge_stats(ROOT / run, AE["d64"])
        if r is None:
            print(f"{name:34s}  -- not found --"); continue
        record("ablation", name, end=r["end"][0], ref=r["ref"], merge=r["merge"][0], ret=r["ret"][0], ret_sd=r["ret"][1], var=r["var"][0])
        print(f"{name:34s} {r['n']:>2d} {fmt(r['end']):>14s} {r['ref']:>8.2f} {fmt(r['merge']):>14s} "
              f"{fmt(r['ret'],1):>16s} {fmt(r['var'],3):>12s}", flush=True)

    # Table 10: shared functional coordinates (init or construction)
    print("\n### TABLE 10: shared coordinates (d=64, IID, k=4, bootstrapped)\n")
    print(f"{'arm':34s} {'N':>2s} {'merge EMD':>14s} {'var merged':>12s} {'cross-model map-D':>20s}")
    for name, run in [
        ("independent init", f"{S}/seed_mlp64"),
        ("shared FULL init", f"{S}/sharedinit_mlp64"),
        ("shared hidden init, indep head", f"{S}/sharedhid_mlp64"),
        ("frozen trunk, indep head", f"{S}/frozentrunk_mlp64"),
        ("CLRG (ours)", f"{S}/merge_clrg64pc_w2048"),
    ]:
        r = merge_stats(ROOT / run, AE["d64"])
        if r is None:
            print(f"{name:34s}  -- not found --"); continue
        md = map_distance(ROOT / run, AE["d64"])
        record("coordinates", name, merge=r["merge"][0], var=r["var"][0])
        print(f"{name:34s} {r['n']:>2d} {fmt(r['merge']):>14s} {fmt(r['var'],3):>12s} "
              f"{md[0]:>13.2f}±{md[1]:.2f} (n={md[2]})", flush=True)
    print("  map-D = RMS per-coordinate disagreement between two maps on the same noise,")
    print("          in units of the data std (see collect_results.map_distance).")

    # Table 1: cross-seed map distance by parameterization
    print("\n### TABLE 1: cross-seed map distance D (mean±std over model pairs)\n")
    for name, run, ae in [("standard MLP d=64", f"{S}/seed_mlp64", "d64"),
                          ("standard MLP d=128", f"{S}/merge_mmd_mlp128", "d128"),
                          ("CLRG d=64", f"{S}/merge_clrg64pc_w2048", "d64"),
                          ("CLRG d=128", f"{S}/merge_clrg128_w2048", "d128")]:
        md = map_distance(ROOT / run, AE[ae])
        record("map_distance", name, D=md[0], D_sd=md[1])
        print(f"  {name:22s} D = {md[0]:.2f} ± {md[1]:.2f}  (n_pairs={md[2]}; "
              f"un-normalised Euclidean {md[3]:.2f})", flush=True)

    # Table 7: non-IID federated (replications -> mean±std)
    print("\n### TABLE: one-round non-IID federated residual-retention (replications)\n")
    reps = [ROOT / f"{S}/{d}" for d in ["fed_noniid_clrg", "fed_r2", "fed_r3"]]
    reps = [r for r in reps if (r / "pooled" / "ckpt_final.pt").exists()]
    rows = [federated_stats(r, AE["d64"]) for r in reps]
    if rows:
        for key, lab in [("single", "best single client"), ("uniform", "uniform average"), ("cw", "count-weighted MERGE (ours)")]:
            v = np.array([r[key] for r in rows])
            record("federated", lab.strip(), ret=v.mean(), ret_sd=v.std())
            print(f"  {lab:28s} residual-retention = {v.mean():.0f}% ± {v.std():.0f}%  (n_rep={len(rows)})")
        cwe = np.array([r["cw_emd"] for r in rows]); pe = np.array([r["pooled_emd"] for r in rows])
        print(f"  merge EMD {cwe.mean():.2f}±{cwe.std():.2f} vs pooled {pe.mean():.2f}±{pe.std():.2f}")
    print("\nDONE")


if __name__ == "__main__":
    main()
