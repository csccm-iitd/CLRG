"""Table 16: predicted / measured function-average / measured weight-average variance."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import load_gen, gen_samples, avg_state  # noqa: E402
DEV = torch.device("cuda")
AE = {"d64": ROOT / "outputs/selection/cifar/ae_d64/current",
      "d128": ROOT / "outputs/selection/cifar/ae_d128/current"}


def out_var(samp):
    """samp [nc, n, d] -> mean over (class, dim) of variance across the n samples."""
    return float(samp.var(dim=1).mean())


def real_var(ae_dir, nc):
    tz = np.load(ae_dir / "test_latents.npy"); ty = np.load(ae_dir / "test_labels.npy")
    return float(np.mean([tz[ty == c][:500].var(0).mean() for c in range(nc)]))


def load_arm(run, arm="refdi"):
    paths = sorted((ROOT / run).glob(f"{arm}_ds*/ckpt_final.pt"))
    gens = [load_gen(p, DEV)[0] for p in paths]
    sds = [{k: v.clone() for k, v in g.state_dict().items()} for g in gens]
    return gens, sds, paths


@torch.no_grad()
def arm_mechanism(run, ae_dir, arm="refdi", ks=(2, 4, 8, 16), boot=10, n=500):
    tz = np.load(ae_dir / "test_latents.npy"); ty = np.load(ae_dir / "test_labels.npy")
    nc, d = int(ty.max()) + 1, tz.shape[1]
    eps = torch.randn(nc, n, d, generator=torch.Generator().manual_seed(4242)).to(DEV)
    Vr = real_var(ae_dir, nc)
    sr = lambda V: (V / Vr) ** 0.5                      # variance -> std-ratio

    gens, sds, paths = load_arm(run, arm)
    N = len(gens)
    member_s = [gen_samples(g, eps) for g in gens]       # cache per-model outputs
    V1_i = np.array([out_var(s) for s in member_s])       # per-model variance
    V1 = float(V1_i.mean())                               # mean single-member var
    work = load_gen(paths[0], DEV)[0]
    # signal estimate: function-average over ALL N members
    Vmu = out_var(torch.stack(member_s).mean(0))

    rng = np.random.default_rng(0)
    rows = []
    for k in ks:
        if k > N:
            continue
        pr, fa, wa, gap = [], [], [], []
        reps = boot if k < N else 1
        for _ in range(reps):
            idx = rng.choice(N, k, replace=False) if k < N else np.arange(N)
            fa_s = torch.stack([member_s[i] for i in idx]).mean(0)   # function-average
            work.load_state_dict(avg_state([sds[i] for i in idx]))
            wa_s = gen_samples(work, eps)                             # weight-average
            pr.append(Vmu + (V1_i[idx].mean() - Vmu) / k)
            fa.append(out_var(fa_s)); wa.append(out_var(wa_s))
            gap.append(float((fa_s - wa_s).abs().max()))
        ms = lambda a: (sr(np.mean(a)), 0.5 * np.std(a) / (np.mean(a) * Vr) ** 0.5)  # delta method
        rows.append(dict(k=k, n=len(fa), pred=ms(pr), fa=ms(fa), wa=ms(wa),
                         gap=np.mean(gap), scale=float(torch.stack(member_s).mean(0).abs().mean())))
    return dict(N=N, V1=sr(V1), V1sd=0.5 * float(V1_i.std()) / (V1 * Vr) ** 0.5,
                Vmu=sr(Vmu), rows=rows)


def ms(t):
    return f"{t[0]:.3f}±{t[1]:.3f}"


def main():
    print("VARIANCE MECHANISM  (std-ratio sqrt(V/V_real); Thm 2 + Prop 3)")
    print("mean±std over bootstrapped k-subsets (k=N row is the single exact subset)\n")
    r = arm_mechanism("outputs/selection/merge_clrg64pc_w2048", AE["d64"], boot=20)
    print(f"CLRG d=64  (N={r['N']} models)   single-member var={r['V1']:.3f}±{r['V1sd']:.3f}   "
          f"signal(N-avg) var={r['Vmu']:.3f}")
    print(f"{'k':>3s} {'reps':>5s} | {'predicted fn-avg':>17s} {'measured fn-avg':>17s} "
          f"{'measured wt-avg':>17s} | {'|fa-wa|max':>11s}")
    for row in r["rows"]:
        record("variance_mechanism", f"clrg/k{row['k']}", pred=row["pred"][0], fa=row["fa"][0], wa=row["wa"][0])
        print(f"{row['k']:>3d} {row['n']:>5d} | {ms(row['pred']):>17s} {ms(row['fa']):>17s} "
              f"{ms(row['wa']):>17s} | {row['gap']:>11.2e}", flush=True)

    print("\nContrast at k=4 (why the parameterization matters):")
    print(f"{'arm':26s} {'N':>2s} {'measured fn-avg':>17s} {'measured wt-avg':>17s} {'|fa-wa|max':>11s}")
    for lab, run, ae in [
        ("CLRG (ours)", "outputs/selection/merge_clrg64pc_w2048", "d64"),
        ("trained-hidden Bures", "outputs/selection/merge_bures64th", "d64"),
        ("standard MLP", "outputs/selection/seed_mlp64", "d64"),
    ]:
        rr = arm_mechanism(run, AE[ae], ks=(4,), boot=20)
        row = rr["rows"][0]
        record("variance_mechanism", f"contrast/{lab}", fa=row["fa"][0], wa=row["wa"][0])
        print(f"{lab:26s} {rr['N']:>2d} {ms(row['fa']):>17s} {ms(row['wa']):>17s} "
              f"{row['gap']:>11.2e}", flush=True)
    print("\nCLRG: fn-avg == wt-avg (|fa-wa|~0, Thm 2 exact) and both match the bagging"
          "\nprediction (Prop 3). Standard MLP: fn-avg stays healthy but wt-avg collapses"
          "\n(large |fa-wa|) — averaging weights is not averaging functions once nonlinear.")


if __name__ == "__main__":
    main()
