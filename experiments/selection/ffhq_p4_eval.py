"""Table 14: FFHQ d=256 unconditional, aggregation strategies compared."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import load_gen, gen_samples, emd_quality, variance_ratio, avg_state  # noqa
from precision_recall import precision_recall  # noqa
DEV = torch.device("cuda")
AE = ROOT / "outputs/selection/ffhq/ae_d256/current"

ARMS = {
    "CLRG (w=2048)": [ROOT / f"outputs/selection/merge_ffhq_clrg/refdi_ds{i}" for i in range(5)],
    "std MLP indep-init": [ROOT / f"outputs/selection/merge_ffhq_std/refdi_ds{i}" for i in range(5)],
    "std MLP shared-init": [ROOT / f"outputs/selection/ffhq_stdsh/rep{i}" for i in range(5)],
    "frozen-trunk+linear": [ROOT / f"outputs/selection/ffhq_frozentrunk/rep{i}" for i in range(5)],
}


def nparams(g):
    return sum(p.numel() for p in g.parameters())


def main():
    tz = np.load(AE / "test_latents.npy"); ty = np.zeros(len(tz), np.int64)
    eps = torch.randn(1, 1000, tz.shape[1], generator=torch.Generator().manual_seed(4242)).to(DEV)
    real = torch.from_numpy(tz[:2000]).float().to(DEV)

    def stats(s):
        return emd_quality(s, tz, ty), variance_ratio(s, tz, ty)

    print("FFHQ d=256 unconditional — deployment-choice table (vs real held-out)")
    print("endpoint: mean±std over the 5 independently trained reps;")
    print("4-merge / var / P / R: mean±std over ALL C(5,4)=5 four-model soups.\n")
    key_samples, merge_pr = {}, {}
    for name, paths in ARMS.items():
        paths = [p for p in paths if (p / "ckpt_final.pt").exists()]
        gens = [load_gen(p / "ckpt_final.pt", DEV)[0] for p in paths]
        if not gens:
            print(f"  {name:24s} MISSING"); continue
        ends = np.array([stats(gen_samples(g, eps))[0] for g in gens])
        sds = [{k: v.clone() for k, v in g.state_dict().items()} for g in gens]
        work = load_gen(paths[0] / "ckpt_final.pt", DEV)[0]
        # every 4-of-n merge -> mean±std on EMD, variance AND precision/recall
        mm, vv, pp, rr = [], [], [], []
        from itertools import combinations
        for idx in list(combinations(range(len(gens)), min(4, len(gens)))):
            work.load_state_dict(avg_state([sds[i] for i in idx]))
            s = gen_samples(work, eps)
            q, v = stats(s); mm.append(q); vv.append(v)
            p, r = precision_recall(s[0][:1000], real); pp.append(p); rr.append(r)
        key_samples[name + " MERGE"] = gen_samples(work, eps)
        merge_pr[name + " MERGE"] = (pp, rr)
        record("ffhq", name, end=ends.mean(), merge=np.mean(mm), var=np.mean(vv), P=np.mean(pp), R=np.mean(rr))
        print(f"  {name:24s} endpoint {ends.mean():6.2f}±{ends.std():4.2f}  "
              f"4-merge {np.mean(mm):6.2f}±{np.std(mm):4.2f}  var {np.mean(vv):.3f}±{np.std(vv):.3f}  "
              f"P {np.mean(pp):.3f}±{np.std(pp):.3f}  R {np.mean(rr):.3f}±{np.std(rr):.3f}  "
              f"params/model {nparams(gens[0])/1e6:.2f}M  n={len(gens)} ({len(mm)} merges)", flush=True)
    # reference (CLRG zero-W)
    ref = load_gen(ROOT / "outputs/selection/merge_ffhq_clrg/refdi_ds0/ckpt_final.pt", DEV)[0]
    ref.W.data.zero_()
    q, v = stats(gen_samples(ref, eps))
    record("ffhq", "reference", emd=q, var=v)
    print(f"  {'Bures reference (free)':24s} EMD {q:6.2f}  var {v:.2f}")
    # output ensemble of std indep models (equal mixture)
    gens = [load_gen(ROOT / f"outputs/selection/merge_ffhq_std/refdi_ds{i}/ckpt_final.pt", DEV)[0]
            for i in range(4)]
    per = eps.shape[1] // 4
    mix = torch.cat([gen_samples(g, eps[:, i*per:(i+1)*per]) for i, g in enumerate(gens)], dim=1)
    q, v = stats(mix); key_samples["ENSEMBLE (4 std)"] = mix
    record("ffhq", "ensemble", emd=q, var=v)
    print(f"  {'ENSEMBLE (4 std models)':24s} EMD {q:6.2f}  var {v:.2f}  "
          f"params 4x{nparams(gens[0])/1e6:.2f}M")
    # distilled student
    dp = ROOT / "outputs/selection/ffhq_distilled/student/ckpt_final.pt"
    if dp.exists():
        st = load_gen(dp, DEV)[0]
        s = gen_samples(st, eps); q, v = stats(s); key_samples["DISTILLED student"] = s
        record("ffhq", "distilled", emd=q, var=v)
        print(f"  {'DISTILLED ensemble':24s} EMD {q:6.2f}  var {v:.2f}  "
              f"params {nparams(st)/1e6:.2f}M (2-stage: sample+retrain)")
    # precision / recall on key arms
    print("precision / recall (k=5, vs real):")
    for name, s in key_samples.items():
        if name in merge_pr:                      # seeded over soups
            pp, rr = merge_pr[name]
            print(f"  {name:24s} P {np.mean(pp):.3f}±{np.std(pp):.3f}  "
                  f"R {np.mean(rr):.3f}±{np.std(rr):.3f}  (n={len(pp)} soups)")
        else:                                     # single object (ensemble / student)
            p, r = precision_recall(s[0][:1000], real)
            record("ffhq", name, P=p, R=r)
            print(f"  {name:24s} P {p:.3f}  R {r:.3f}  (single model, no seed spread)")


if __name__ == "__main__":
    main()
