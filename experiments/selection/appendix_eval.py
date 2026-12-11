"""Appendix experiments (models from scripts/regen/jobs_appendix*.txt).

--part d64    reference ablation and synchronised randomness, CIFAR d=64
--part ffhq   feature width and parameter counts, member / k-sweep, reference ablation and synchronised randomness, FFHQ d=256
--part modes  shared pooled moments for mode-split clients and IID shards
--part fed    Dirichlet label skew
--part fed2   Dirichlet label skew, all owned classes trained at every step
"""
from __future__ import annotations
import argparse
import sys
from itertools import combinations
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import load_gen, gen_samples, emd_quality, variance_ratio, avg_state  # noqa
from collect_results import merge_stats, fmt, AE  # noqa
from precision_recall import precision_recall  # noqa
DEV = torch.device("cuda")
S = ROOT / "outputs/selection"
R = S / "appendix"
AE256 = S / "ffhq/ae_d256/current"


def part_d64():
    print("### reference ablation (CIFAR d=64, same phi and linear head, k=4)")
    print(f"{'arm':30s} {'N':>2s} {'endpoint':>12s} {'ref':>7s} {'merge':>12s} {'retention%':>12s} {'var':>12s}")
    arms = [("Bures (paper CLRG)", S / "merge_clrg64pc_w2048"),
            ("diagonal (affine)", R / "ref_affine_d64"),
            ("mean only (A=I)", R / "ref_mean_d64"),
            ("none (mu=0, A=0)", R / "ref_none_d64")]
    for name, run in arms:
        r = merge_stats(run, AE["d64"])
        record("appendix_d64", f"ref/{name}", end=r["end"][0], ref=r["ref"], merge=r["merge"][0], ret=r["ret"][0], var=r["var"][0])
        print(f"{name:30s} {r['n']:>2d} {fmt(r['end']):>12s} {r['ref']:>7.2f} {fmt(r['merge']):>12s} "
              f"{fmt(r['ret'], 1):>12s} {fmt(r['var'], 3):>12s}", flush=True)
    print("\n### synchronised randomness (CIFAR d=64, 4 disjoint IID shards, k=4)")
    for arm in ["indep", "sharedinit", "sharedall", "clrg"]:
        r = merge_stats(R / "sync_d64" / arm, AE["d64"])
        record("appendix_d64", f"sync/{arm}", merge=r["merge"][0], ret=r["ret"][0], var=r["var"][0])
        print(f"{arm:30s} {r['n']:>2d} {fmt(r['end']):>12s} {r['ref']:>7.2f} {fmt(r['merge']):>12s} "
              f"{fmt(r['ret'], 1):>12s} {fmt(r['var'], 3):>12s}", flush=True)


def ffhq_ctx():
    tz = np.load(AE256 / "test_latents.npy"); ty = np.zeros(len(tz), np.int64)
    eps = torch.randn(1, 1000, tz.shape[1], generator=torch.Generator().manual_seed(4242)).to(DEV)
    real = torch.from_numpy(tz[:2000]).float().to(DEV)
    return tz, ty, eps, real


def ffhq_row(name, run, ctx, ks=(4,), boot=10, ref=True):
    tz, ty, eps, real = ctx
    paths = sorted(run.glob("*/ckpt_final.pt"))
    if not paths:
        print(f"{name:28s} MISSING {run}"); return
    gens = [load_gen(p, DEV)[0] for p in paths]

    def st(s):
        p, r = precision_recall(s[0][:1000], real)
        return np.array([emd_quality(s, tz, ty), variance_ratio(s, tz, ty), p, r])

    end = np.stack([st(gen_samples(g, eps)) for g in gens])
    npar = sum(p.numel() for p in gens[0].parameters())
    nbuf = sum(b.numel() for b in gens[0].buffers())
    m, s_ = end.mean(0), end.std(0)
    record("appendix_ffhq", f"{name}/member", emd=m[0], var=m[1], P=m[2], R=m[3], params=npar, buffers=nbuf)
    print(f"{name:28s} N={len(gens):2d} params {npar/1e6:.2f}M (+{nbuf/1e6:.2f}M frozen)  "
          f"MEMBER EMD {m[0]:.2f}±{s_[0]:.2f} var {m[1]:.3f} P {m[2]:.3f}±{s_[2]:.3f} R {m[3]:.3f}±{s_[3]:.3f}")
    if ref and hasattr(gens[0], "W"):
        g0 = load_gen(paths[0], DEV)[0]; g0.W.data.zero_()
        e = st(gen_samples(g0, eps))
        record("appendix_ffhq", f"{name}/reference", emd=e[0], var=e[1], P=e[2], R=e[3])
        print(f"{'':28s} REFERENCE  EMD {e[0]:.2f} var {e[1]:.3f} P {e[2]:.3f} R {e[3]:.3f}")
    sds = [{k: v.clone() for k, v in g.state_dict().items()} for g in gens]
    work = load_gen(paths[0], DEV)[0]
    rng = np.random.default_rng(0)
    for k in ks:
        if k > len(gens):
            continue
        allc = list(combinations(range(len(gens)), k))
        subs = allc if len(allc) <= boot else [allc[i] for i in rng.choice(len(allc), boot, replace=False)]
        res = []
        for idx in subs:
            work.load_state_dict(avg_state([sds[i] for i in idx]))
            res.append(st(gen_samples(work, eps)))
        res = np.stack(res); m, s_ = res.mean(0), res.std(0)
        record("appendix_ffhq", f"{name}/merge{k}", emd=m[0], var=m[1], P=m[2], R=m[3])
        print(f"{'':28s} MERGE k={k:2d} EMD {m[0]:.2f}±{s_[0]:.2f} var {m[1]:.3f} "
              f"P {m[2]:.3f}±{s_[2]:.3f} R {m[3]:.3f}±{s_[3]:.3f}  ({len(subs)} subsets)", flush=True)


def part_ffhq():
    ctx = ffhq_ctx()
    print("### FFHQ CLRG members and k-sweep (w=2048)")
    ffhq_row("CLRG w=2048", S / "merge_ffhq_clrg", ctx, ks=(2, 4, 8, 16))
    print("\n### feature width (deployed vs ensemble parameters)")
    for w in (512, 1024):
        ffhq_row(f"CLRG w={w}", R / f"ffhq_clrg_w{w}", ctx, ks=(4,))
    ffhq_row("std MLP indep (ensemble unit)", S / "merge_ffhq_std", ctx, ks=(4,), ref=False)
    print("\n### reference ablation (FFHQ)")
    for r in ("affine", "mean", "none"):
        ffhq_row(f"ref={r}", R / f"ref_{r}_ffhq", ctx, ks=(4,))
    print("\n### synchronised randomness (FFHQ, 4 IID shards)")
    for arm in ["indep", "sharedinit", "sharedall", "clrg"]:
        ffhq_row(arm, R / "sync_ffhq" / arm, ctx, ks=(4,), ref=False)


def part_modes():
    from collect_results import eps_for
    from modesplit_coverage import mode_centroids, analyze
    from mixture_aggregation import mixture_samples, _Fixed
    import modesplit_coverage as MC
    tz, ty, eps = eps_for(AE["d64"])
    tm_te = np.load(AE["d64"] / "test_modes.npy"); tm_tr = np.load(AE["d64"] / "train_modes.npy")
    M = int(tm_te.max()) + 1; nc = int(ty.max()) + 1
    cent = mode_centroids(tz, ty, tm_te, nc, M)
    wts = np.array([(tm_tr == m).sum() for m in range(M)], float); wts /= wts.sum()
    orig = MC.gen_samples
    MC.gen_samples = lambda g, e: g.s if isinstance(g, _Fixed) else orig(g, e)
    pooled = load_gen(S / "modesplit/pooled/ckpt_final.pt", DEV)[0]
    analyze("pooled (centralized)", pooled, eps, tz, ty, tm_te, cent, nc, M)
    e = torch.randn(4000, eps.shape[2], generator=torch.Generator().manual_seed(7)).to(DEV)

    def kd(ga, gb):
        d2 = 0.0
        with torch.no_grad():
            for c in range(nc):
                pa = ga.phi(e, torch.full((len(e),), c, dtype=torch.long, device=DEV))
                K = pa.T @ pa / len(e); dW = ga.W.data[c] - gb.W.data[c]
                d2 += float(torch.einsum("ij,jk,ik->", dW, K, dW))
        return np.sqrt(d2 / nc)

    for tag, runs in [("paper: client-local moments", ["modesplit", "modesplit_rep1", "modesplit_rep2"]),
                      ("shared pooled moments", [f"appendix/modesplit_shared_rep{i}" for i in range(3)])]:
        print(f"\n=== mode-split, {tag} ===")
        for run in runs:
            cl = [load_gen(S / run / f"client_{m}/ckpt_final.pt", DEV)[0] for m in range(M)]
            sds = [c.state_dict() for c in cl]
            mu_spread = float(torch.stack([sd["ref_mu"] for sd in sds]).std(0).mean())
            print(f"[{run}] mean over classes of std_m(mu_c): {mu_spread:.4f}")
            w = load_gen(S / run / "client_0/ckpt_final.pt", DEV)[0]
            Ws = torch.stack([c.W.data for c in cl])
            tw = torch.tensor(wts, device=DEV, dtype=Ws.dtype)[:, None, None, None]
            w.W.data.copy_((Ws * tw).sum(0))
            analyze("  AVERAGE (W only, paper eval)", w, eps, tz, ty, tm_te, cent, nc, M)
            full = {k: sum(float(wts[i]) * sds[i][k] for i in range(M)) for k in sds[0]}
            w.load_state_dict(full)
            analyze("  AVERAGE (all of mu,A,W)", w, eps, tz, ty, tm_te, cent, nc, M)
            analyze("  MIXTURE", _Fixed(mixture_samples(cl, wts, eps)), eps, tz, ty, tm_te, cent, nc, M)
            ms = [kd(cl[i], cl[j]) for i in range(M) for j in range(i + 1, M)]
            print(f"  K-dist between clients {np.mean(ms):.3f}", flush=True)
        nul = "modesplit_iidnull" if "paper" in tag else "appendix/iidnull_shared_rep0"
        iid = [load_gen(S / nul / f"client_{i}/ckpt_final.pt", DEV)[0] for i in range(3)]
        ii = [kd(iid[i], iid[j]) for i in range(3) for j in range(i + 1, 3)]
        print(f"  IID-null K-dist ({nul}) {np.mean(ii):.3f}")


def part_fed():
    from federated_general import eval_fed
    pooled = "outputs/selection/fed_scale_pooled/pooled/ckpt_final.pt"
    print(f"{'setting':34s} {'clients':>7s} {'retention%':>11s} {'merge EMD':>10s} {'pooled':>8s} {'var':>5s}")
    for a in ["0.1", "0.3", "1.0", "10.0"]:
        d = S / "fed_dir" if a == "0.3" else R / f"fed_dir_a{a}"
        r = eval_fed(d, ROOT / pooled, AE["d64"], k=None)
        print(f"{'k=10 Dirichlet(' + a + ')':34s} {r['n_clients']:>7d} {r['ret']:>10.0f}% "
              f"{r['merge_emd']:>10.2f} {r['pool_emd']:>8.2f} {r['var']:>5.2f}", flush=True)


def eval_fed_full(client_dir, pooled_ckpt, ae_dir):
    """Count-weighted one-round merge of the WHOLE per-class affine map (mu_c, A_c, W_c).
    G is jointly affine in (mu, A, W), so this is still exact function averaging; the
    paper's eval (federated_general.eval_fed) averages W only and keeps client 0's moments."""
    from collect_results import eps_for, per_class_emd
    from federated_general import counts_from_ckpt
    tz, ty, eps = eps_for(ae_dir); nc = eps.shape[0]
    paths = sorted(Path(client_dir).glob("client_*/ckpt_final.pt"), key=lambda p: int(p.parent.name.split("_")[1]))
    gens, C = [], []
    for p in paths:
        g, a = load_gen(p, DEV); gens.append(g)
        if a.get("train_idx"):          # absolute per-class counts of this client's partition
            y = np.load(Path(ae_dir) / "train_labels.npy")
            ip = Path(client_dir) / Path(a["train_idx"]).name   # partition file lives next to the clients
            C.append(np.bincount(y[np.load(ip)], minlength=nc).astype(float))
        else:
            C.append(counts_from_ckpt(a, nc))
    cw = torch.from_numpy(np.stack(C)).float().to(DEV)
    wn = cw / cw.sum(0).clamp_min(1e-9)                     # [clients, nc]
    merged = load_gen(paths[0], DEV)[0]
    for name in ("W", "ref_mu", "ref_A"):
        T = torch.stack([getattr(g, name).data for g in gens])  # [clients, nc, ...]
        getattr(merged, name).data.copy_((wn.view(*wn.shape, *[1] * (T.dim() - 2)) * T).sum(0))
    ref = load_gen(paths[0], DEV)[0]
    ref.ref_mu.data.copy_(merged.ref_mu.data); ref.ref_A.data.copy_(merged.ref_A.data); ref.W.data.zero_()
    pooled = load_gen(Path(pooled_ckpt), DEV)[0]
    pref = load_gen(Path(pooled_ckpt), DEV)[0]; pref.W.data.zero_()
    rfe, pool = per_class_emd(pref, eps, tz, ty).mean(), per_class_emd(pooled, eps, tz, ty).mean()
    cwe = per_class_emd(merged, eps, tz, ty).mean()
    return dict(n=len(gens), ret=(rfe - cwe) / (rfe - pool) * 100, merge_emd=cwe, pool_emd=pool,
                ref_emd=rfe, var=variance_ratio(gen_samples(merged, eps), tz, ty))


def part_fed2():
    pooled = ROOT / "outputs/selection/fed_scale_pooled/pooled/ckpt_final.pt"
    print("Full-state (mu,A,W) count-weighted one-round merge; reference = pooled-moment W=0")
    print(f"{'setting':40s} {'n':>3s} {'retention%':>11s} {'merge':>7s} {'pooled':>7s} {'ref':>7s} {'var':>5s}")
    rows = [("k=5 disjoint pairs", S / "fed_noniid_clrg", S / "fed_noniid_clrg/pooled/ckpt_final.pt"),
            ("k=10 singletons", S / "fed_k10", pooled), ("k=20 overlap", S / "fed_k20", pooled)]
    rows += [(f"Dir({a}) local moments", (S / "fed_dir") if a == "0.3" else R / f"fed_dir_a{a}", pooled)
             for a in ("0.1", "0.3", "1.0", "10.0")]
    rows += [(f"Dir({a}) std partition, all classes/step, draw {d}", R / f"feddirall_a{a}_d{d}", pooled)
             for a in ("0.1", "0.3", "1.0", "10.0") for d in range(3)]
    for lab, d, pl in rows:
        if len(list(Path(d).glob("client_*/ckpt_final.pt"))) < 5:
            print(f"{lab:40s} (not trained yet)"); continue
        r = eval_fed_full(d, pl, AE["d64"])
        record("appendix_fed2", lab.strip(), ret=r["ret"], merge=r["merge_emd"], pooled=r["pool_emd"])
        print(f"{lab:40s} {r['n']:>3d} {r['ret']:>10.0f}% {r['merge_emd']:>7.2f} {r['pool_emd']:>7.2f} "
              f"{r['ref_emd']:>7.2f} {r['var']:>5.2f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True, choices=["d64", "ffhq", "modes", "fed", "fed2"])
    {"d64": part_d64, "ffhq": part_ffhq, "modes": part_modes, "fed": part_fed, "fed2": part_fed2}[p.parse_args().part]()
