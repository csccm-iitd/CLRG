"""New appendix result "merge 64 generators into one" (AFHQ-cat, StyleGAN2 W space): statistics and tiles.

Members: outputs/camera_ready/new_results/kmerge_cat/{std,clrg}/refdi_ds{0..63}/ckpt_final.pt (cr_new_kmerge_train.sh; member i was
trained on shard i:64 of the 60k AFHQ-cat W codes). For k in 1, 2, 4, ..., 64 the merge is the weight average (avg_state) of the
FIRST k members (members 0..k-1; fixed rule, no selection).
Statistics (same measurement as cr_fig1_stats.py): 2000 samples (noise seed 4242) against the first 2000 held-out W codes:
  std ratio  = mean per-dim std of samples / of held-out codes,  P / R = precision / recall (k = 5 nearest neighbours) in W,
  kept       = centred second moment of the merge / mean centred second moment of its k members (the variance law's left side),
  rho        = mean pairwise correlation of the centred member maps on shared noise (Theorem 2's rho-bar), over the k members,
  law        = (1 + (k - 1) rho) / k.
For the Standard arm the function average (mean of the k members' outputs on the same noise) is measured as well; for CLRG the
weight average is the function average (max abs difference recorded as delta_max).
Tiles: first 3 noise vectors of seed 11 (as the camera-ready galleries), decoded by the frozen StyleGAN2-ADA AFHQ-cat synthesis network,
for k = 1, 4, 16, 64 and both arms -> outputs/camera_ready/new_results/kmerge_cat/tiles.npz  tiles_{arm} uint8 [4, 3, 512, 512, 3].
Numbers -> results/cr_new_kmerge.json (tools/record.py, group cr_new_kmerge) and kmerge_cat/stats.json.
Usage: CUDA_VISIBLE_DEVICES=0 python cr_new_kmerge_eval.py [KMAX=64]
"""
import copy, itertools, json, os, sys, types
from pathlib import Path

os.environ["SG_MODEL"] = "afhqcat"
sys.modules.setdefault("ot", types.ModuleType("ot"))   # POT is imported by merge_eval but unused for load_gen/avg_state
import numpy as np, torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base")); sys.path.insert(0, str(ROOT / "experiments" / "selection"))
sys.path.insert(0, str(ROOT / "tools"))
from merge_eval import load_gen, avg_state  # noqa: E402
from precision_recall import precision_recall  # noqa: E402
from stylegan_latents import decode, OUT as AE  # noqa: E402
from record import record  # noqa: E402

KMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 64
KS = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= KMAX]
KTILE = [k for k in (1, 4, 16, 64) if k <= KMAX]
DEV = "cuda"
RUN = ROOT / "outputs/camera_ready/new_results/kmerge_cat"
real = torch.from_numpy(np.load(AE / "test_latents.npy")[:2000]).float().to(DEV)
eps = torch.randn(2000, 512, generator=torch.Generator().manual_seed(4242)).to(DEV)
eps_tile = torch.randn(12, 512, generator=torch.Generator().manual_seed(11))[:3].to(DEV)
u8 = lambda x: (x.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


@torch.no_grad()
def samp(g, e=eps):
    return g(e, torch.zeros(len(e), dtype=torch.long, device=DEV), torch.ones(len(e), device=DEV))


def st(z):
    p, r = precision_recall(z, real)
    return dict(std_ratio=float(z.std(0).mean() / real.std(0).mean()), P=p, R=r)


def rho_bar(C):
    if len(C) == 1:
        return 1.0, 1.0, 1.0
    r = [float((C[i] * C[j]).mean() / (C[i].pow(2).mean() * C[j].pow(2).mean()).sqrt()) for i, j in itertools.combinations(range(len(C)), 2)]
    return float(np.mean(r)), float(np.min(r)), float(np.max(r))


stats, tiles = {}, {}
for arm in ("std", "clrg"):
    gs = [load_gen(RUN / arm / f"refdi_ds{d}" / "ckpt_final.pt", DEV)[0] for d in range(KMAX)]
    sds = [{k: v.clone() for k, v in g.state_dict().items()} for g in gs]
    Y = [samp(g).double() for g in gs]                              # member outputs on shared noise
    C = [y - y.mean(0) for y in Y]
    v = [float(c.pow(2).mean()) for c in C]
    mem = [st(y.float()) for y in Y]
    stats[f"{arm}_members"] = {k: float(np.mean([m[k] for m in mem])) for k in mem[0]}
    stats[f"{arm}_members"]["std_ratio_min"] = float(np.min([m["std_ratio"] for m in mem]))
    stats[f"{arm}_members"]["std_ratio_max"] = float(np.max([m["std_ratio"] for m in mem]))
    record("cr_new_kmerge", f"cat_{arm}_members", **stats[f"{arm}_members"])
    print(arm, "members (mean over %d):" % KMAX, stats[f"{arm}_members"], flush=True)
    tiles[arm] = []
    for k in KS:
        avg = copy.deepcopy(gs[0]); avg.load_state_dict(avg_state(sds[:k]))
        ya = samp(avg).double(); ca = ya - ya.mean(0)
        rho, rmin, rmax = rho_bar(C[:k])
        d = st(ya.float()); d.update(kept=float(ca.pow(2).mean()) / float(np.mean(v[:k])), rho=rho, rho_min=rmin, rho_max=rmax,
                                     law=(1 + (k - 1) * rho) / k)
        yf = torch.stack(Y[:k]).mean(0); cf = yf - yf.mean(0)
        df = st(yf.float()); df["kept"] = float(cf.pow(2).mean()) / float(np.mean(v[:k]))
        d.update(delta_max=float((ya - yf).abs().max()), delta_rel=float((ya - yf).pow(2).mean().sqrt() / np.mean(v[:k]) ** .5))
        d.update({f"fun_{a}": b for a, b in df.items()})
        stats[f"{arm}_k{k}"] = d
        # record() rounds to 6 decimals: tiny quantities are also stored as log10 (-inf -> -99)
        lg = lambda v: float(np.log10(v)) if v > 0 else -99.0
        record("cr_new_kmerge", f"cat_{arm}_k{k}", **d, kept_log10=lg(d["kept"]), delta_max_log10=lg(d["delta_max"]),
               law_minus_kept=d["law"] - d["kept"])
        print(f"{arm:5s} k={k:3d} wt-avg std {d['std_ratio']:.3f} P {d['P']:.3f} R {d['R']:.3f} kept {d['kept']:.4f} | "
              f"rho {rho:.4f} law {d['law']:.4f} | fun-avg std {df['std_ratio']:.3f} P {df['P']:.3f} R {df['R']:.3f} kept {df['kept']:.4f}"
              f" | delta_max {d['delta_max']:.2e}", flush=True)
        if k in KTILE:
            tiles[arm].append(u8(decode(samp(avg, eps_tile))))
    del gs, sds, Y, C; torch.cuda.empty_cache()
np.savez(RUN / "tiles.npz", **{f"tiles_{a}": np.stack(t) for a, t in tiles.items()}, ks=np.array(KTILE))
(RUN / "stats.json").write_text(json.dumps(stats, indent=1))
print("wrote", RUN / "tiles.npz", RUN / "stats.json", flush=True)
