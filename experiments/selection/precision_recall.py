"""Table 9: improved precision and recall (k=5) in the latent space."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import (load_gen, gen_samples, avg_state, reference_samples,  # noqa
                        variance_ratio)
from collect_results import eps_for, AE  # noqa
DEV = torch.device("cuda")


def knn_radii(X, k=5):
    d = torch.cdist(X, X); d.fill_diagonal_(float("inf"))
    return d.topk(k, largest=False).values[:, -1]  # dist to k-th neighbour


def precision_recall(gen, real, k=5):
    """frac of gen inside real-manifold (precision) and real inside gen-manifold (recall)."""
    gr = knn_radii(gen, k); rr = knn_radii(real, k)
    d = torch.cdist(gen, real)                    # [ng, nr]
    prec = (d <= rr[None, :]).any(1).float().mean().item()   # gen point within some real ball
    rec = (d <= gr[:, None]).any(0).float().mean().item()    # real point within some gen ball
    return prec, rec


def _pr_of(samples, real, tz, ty, k=5):
    d = samples.shape[-1]
    g = samples.reshape(-1, d)
    g = g[torch.randperm(len(g), generator=torch.Generator().manual_seed(0))[:len(real)]]   # seeded: reproducible P/R
    p, r = precision_recall(g, real, k)
    return p, r, variance_ratio(samples, tz, ty)


def arm_pr(run, ae_dir, arm="refdi", k=5, boot=20, ksub=4):
    """Merge P/R/var over bootstrapped k-subsets AND member P/R/var over all N models."""
    tz, ty, eps = eps_for(ae_dir)
    nc = eps.shape[0]
    real = torch.from_numpy(np.concatenate([tz[ty == c][:400] for c in range(nc)])).float().to(DEV)
    paths = sorted(Path(run).glob(f"{arm}_ds*/ckpt_final.pt"))
    gens = [load_gen(p, DEV)[0] for p in paths]
    sds = [{kk: v.clone() for kk, v in g.state_dict().items()} for g in gens]
    work = load_gen(paths[0], DEV)[0]
    n = len(gens)
    rng = np.random.default_rng(0); ps, rs, vs = [], [], []
    for _ in range(boot if n > ksub else 1):
        idx = rng.choice(n, min(ksub, n), replace=False)
        work.load_state_dict(avg_state([sds[i] for i in idx]))
        p, r, v = _pr_of(gen_samples(work, eps), real, tz, ty, k)
        ps.append(p); rs.append(r); vs.append(v)
    # members: every trained model, not just the first
    mp, mr, mv = [], [], []
    for g in gens:
        p, r, v = _pr_of(gen_samples(g, eps), real, tz, ty, k)
        mp.append(p); mr.append(r); mv.append(v)
    ref_s = reference_samples(gens[0], eps)
    ref = _pr_of(ref_s, real, tz, ty, k) if ref_s is not None else None
    st = lambda a: (float(np.mean(a)), float(np.std(a)))
    return dict(n=n, nboot=len(ps), prec=st(ps), rec=st(rs), var=st(vs),
                m_prec=st(mp), m_rec=st(mr), m_var=st(mv), ref=ref)


def main():
    print("Improved Precision/Recall (k=5, latent space); merge = 4-model soup.")
    print("mean±std: merge over bootstrapped 4-subsets, members over all N trained models.\n")
    hdr = (f"{'arm':30s} {'N':>2s} | {'merge P↑':>12s} {'merge R↑':>12s} {'merge var':>12s} | "
           f"{'member P':>12s} {'member R':>12s} {'member var':>12s} | {'reference P/R/var':>18s}")
    print(hdr)
    f2 = lambda t: f"{t[0]:.3f}±{t[1]:.3f}"
    for lab, run, ae in [
        ("CLRG (ours) d=64", "outputs/selection/merge_clrg64pc_w2048", "d64"),
        ("trained-hidden Bures d=64", "outputs/selection/merge_bures64th", "d64"),
        ("standard MLP d=64", "outputs/selection/seed_mlp64", "d64"),
        ("CLRG (ours) d=128", "outputs/selection/merge_clrg128_w2048", "d128"),
        ("trained-hidden Bures d=128", "outputs/selection/merge_mmd_bures128", "d128"),
        ("standard MLP d=128", "outputs/selection/merge_mmd_mlp128", "d128"),
    ]:
        r = arm_pr(run, AE[ae])
        ref = ("  --  " if r["ref"] is None else
               f"{r['ref'][0]:.3f}/{r['ref'][1]:.3f}/{r['ref'][2]:.3f}")
        record("precision_recall", lab, P=r["prec"][0], R=r["rec"][0], var=r["var"][0], member_P=r["m_prec"][0], member_R=r["m_rec"][0], member_var=r["m_var"][0])
        if r["ref"] is not None:
            record("precision_recall", lab, ref_P=r["ref"][0], ref_R=r["ref"][1])
        print(f"{lab:30s} {r['n']:>2d} | {f2(r['prec']):>12s} {f2(r['rec']):>12s} {f2(r['var']):>12s} | "
              f"{f2(r['m_prec']):>12s} {f2(r['m_rec']):>12s} {f2(r['m_var']):>12s} | {ref:>18s}", flush=True)
    print("\nCollapse -> recall≈0 (few real points covered); healthy merge -> both high.")


if __name__ == "__main__":
    main()
