"""Table 7b: federated regimes -- client scaling, overlap, Dirichlet label skew."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import load_gen, gen_samples, variance_ratio  # noqa
from collect_results import per_class_emd, eps_for, AE  # noqa
DEV = torch.device("cuda")


def counts_from_ckpt(a, nc):
    n = np.zeros(nc)
    if a.get("own_classes"):
        for c in a["own_classes"].split(","):
            n[int(c)] = 1.0
    elif a.get("class_probs"):
        p = np.array([float(x) for x in a["class_probs"].split(",")]); n = p / p.sum()
    return n


def eval_fed(client_dir, pooled_ckpt, ae_dir, k):
    tz, ty, eps = eps_for(ae_dir); nc = eps.shape[0]
    paths = sorted(Path(client_dir).glob("client_*/ckpt_final.pt"),
                   key=lambda p: int(p.parent.name.split("_")[1]))
    gens, counts = [], []
    for p in paths:
        g, a = load_gen(p, DEV); gens.append(g); counts.append(counts_from_ckpt(a, nc))
    C = np.stack(counts)                                  # [n_clients, nc]
    W = torch.stack([g.W.data for g in gens])             # [n_clients, nc, d, fw]
    cw = torch.from_numpy(C).float().to(DEV)
    Wm = (cw[:, :, None, None] * W).sum(0) / cw.sum(0).clamp_min(1e-9)[:, None, None]
    merged = load_gen(paths[0], DEV)[0]; merged.W.data.copy_(Wm)
    ref = load_gen(paths[0], DEV)[0]; ref.W.data.zero_()
    pooled = load_gen(Path(pooled_ckpt), DEV)[0]
    rfe = per_class_emd(ref, eps, tz, ty).mean()
    pool = per_class_emd(pooled, eps, tz, ty).mean()
    cwe = per_class_emd(merged, eps, tz, ty).mean()
    ret = (rfe - cwe) / (rfe - pool) * 100
    cov = float((C.sum(0) > 0).mean())                   # frac of classes owned by someone
    return dict(n_clients=len(gens), ret=ret, merge_emd=cwe, pool_emd=pool,
                var=variance_ratio(gen_samples(merged, eps), tz, ty), coverage=cov)


def main():
    pooled = "outputs/selection/fed_scale_pooled/pooled/ckpt_final.pt"
    print(f"{'setting':38s} {'clients':>7s} {'retention%':>11s} {'merge EMD':>10s} {'pooled':>8s} {'var':>5s}")
    for lab, d in [
        ("k=5 disjoint pairs (main)", "outputs/selection/fed_noniid_clrg"),
        ("k=10 disjoint singletons", "outputs/selection/fed_k10"),
        ("k=20, 2 clients/class (overlap)", "outputs/selection/fed_k20"),
        ("k=10 Dirichlet(0.3) label skew", "outputs/selection/fed_dir"),
    ]:
        pl = pooled if "noniid" not in d else "outputs/selection/fed_noniid_clrg/pooled/ckpt_final.pt"
        r = eval_fed(d, pl, AE["d64"], k=None)
        record("federated_general", lab.strip(), ret=r["ret"], merge=r["merge_emd"], pooled=r["pool_emd"], var=r["var"])
        print(f"{lab:38s} {r['n_clients']:>7d} {r['ret']:>10.0f}% {r['merge_emd']:>10.2f} "
              f"{r['pool_emd']:>8.2f} {r['var']:>5.2f}", flush=True)
    print("\nAll are count-weighted one-round merges; pooled = centralized upper bound.")


if __name__ == "__main__":
    main()
