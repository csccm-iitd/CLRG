"""T5: P/R (and EMD/var) of plain activation-matching Re-Basin average on the seed_mlp64 models.
Same protocol and same subset sampling as experiments/selection/repair_cocktail.py (seed 0, 8 groups of k=4),
which did not record P/R for the 'activation' arm. Records into the NEW group cr_t5_activation."""
import sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "experiments" / "selection"
sys.path.insert(0, str(S)); sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "references" / "base"))
from record import record
from merge_eval import load_gen, avg_state, gen_samples, emd_quality, variance_ratio, dataset_bures_samples
from rebasin_eval import align_state
from precision_recall import precision_recall
DEV = torch.device("cuda")
ae = ROOT / "outputs/selection/cifar/ae_d64/current"
run = ROOT / "outputs/selection/seed_mlp64"; clrg = ROOT / "outputs/selection/merge_clrg64pc_w2048"
tz = np.load(ae / "test_latents.npy"); ty = np.load(ae / "test_labels.npy"); nc, dim = int(ty.max()) + 1, tz.shape[1]
eps = torch.randn(nc, 500, dim, generator=torch.Generator().manual_seed(4242)).to(DEV)
real = torch.from_numpy(np.concatenate([tz[ty == c][:400] for c in range(nc)])).float().to(DEV)
def pr(smp):
    g = smp.reshape(-1, dim); g = g[torch.randperm(len(g), generator=torch.Generator().manual_seed(0))[:len(real)]]
    return precision_recall(g, real)
ref = emd_quality(dataset_bures_samples(ae, eps, DEV), tz, ty)
paths = sorted(run.glob("refdi_ds*/ckpt_final.pt")); gens = [load_gen(q, DEV)[0] for q in paths]
sds = [{k: v.clone() for k, v in g.state_dict().items()} for g in gens]; work = load_gen(paths[0], DEV)[0]
cn = len(sorted(clrg.glob("refdi_ds*/ckpt_final.pt")))
rng = np.random.default_rng(0); N, kk = len(gens), 4
acc = {k: [] for k in ("q", "v", "p", "r", "ret")}
for gi in range(8):
    idx = rng.choice(N, kk, replace=False); rng.choice(cn, kk, replace=False)   # keep rng stream identical to repair_cocktail.py
    G = [gens[i] for i in idx]; Sx = [sds[i] for i in idx]
    end = np.mean([emd_quality(gen_samples(g, eps), tz, ty) for g in G])
    Sa = [Sx[0]] + [align_state(G[0], G[j], Sx[j]) for j in range(1, kk)]
    with torch.no_grad():
        work.load_state_dict(avg_state(Sa)); s = gen_samples(work, eps)
        q = emd_quality(s, tz, ty); p, r = pr(s)
    for k, v in zip(acc, (q, variance_ratio(s, tz, ty), p, r, (ref - q) / (ref - end))): acc[k].append(v)
    print(gi, q, acc["v"][-1], p, r, flush=True)
m = {k: float(np.mean(v)) for k, v in acc.items()}; sd = {k: float(np.std(v)) for k, v in acc.items()}
record("cr_t5_activation", "seed_mlp64/activation", emd=m["q"], var=m["v"], P=m["p"], R=m["r"], ret=m["ret"] * 100,
       emd_sd=sd["q"], var_sd=sd["v"], P_sd=sd["p"], R_sd=sd["r"], ret_sd=sd["ret"] * 100, groups=8)
print("mean", m, "sd", sd)
