"""New appendix result "exact unlearning by subtraction" (AFHQ-cat W space): statistics and tiles.
Members: outputs/camera_ready/new_results/unlearn_cat/{std,clrg}/client{0..3}/ckpt_final.pt (cr_new_unlearn_train.sh; client 3 owns
only dark cats). Models: each client; the weight average of the 4 (avg_state); the subtraction (4 W_avg - W_3) / 3 computed from the
merged state dict and client 3's state dict alone; the weight average of clients 0..2 ("retrained without client 3").
Per model: 1000 samples (noise seed 4242, the first 1000 of the 2000 used by cr_fig1_stats.py) -> std ratio, precision / recall (k = 5) in
W against the first 2000 held-out codes, and the dark-cat share (decoded image luminance below the partition threshold).
Subtraction vs retrained: max abs weight difference, max abs output difference on the 1000 samples, and that RMS difference relative
to the member std. Tiles: first 3 noise vectors of seed 11 for client 3, average of 4, subtraction, average of 3 -> tiles.npz.
Numbers -> results/cr_new_unlearn.json (group cr_new_unlearn) and unlearn_cat/stats.json.  Usage: CUDA_VISIBLE_DEVICES=0 python cr_new_unlearn_eval.py
"""
import copy, json, os, sys, types
from pathlib import Path
os.environ["SG_MODEL"] = "afhqcat"
sys.modules.setdefault("ot", types.ModuleType("ot"))
import numpy as np, torch  # noqa: E402
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base")); sys.path.insert(0, str(ROOT / "experiments" / "selection"))
sys.path.insert(0, str(ROOT / "tools"))
from merge_eval import load_gen, avg_state  # noqa: E402
from precision_recall import precision_recall  # noqa: E402
from stylegan_latents import decode, OUT as AE  # noqa: E402
from record import record  # noqa: E402

DEV = "cuda"; RUN = ROOT / "outputs/camera_ready/new_results/unlearn_cat"
part = json.loads((RUN / "partition.json").read_text()); THR = part["threshold"]
real = torch.from_numpy(np.load(AE / "test_latents.npy")[:2000]).float().to(DEV)
eps = torch.randn(2000, 512, generator=torch.Generator().manual_seed(4242))[:1000].to(DEV)
eps_tile = torch.randn(12, 512, generator=torch.Generator().manual_seed(11))[:3].to(DEV)
WL = torch.tensor([0.299, 0.587, 0.114])[None, :, None, None]
u8 = lambda x: (x.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def lum(img):   # as cr_new_unlearn_attr.py
    H, W = img.shape[-2:]
    return (img[:, :, H // 4: 3 * H // 4, W // 4: 3 * W // 4] * WL).sum(1).mean((1, 2))


@torch.no_grad()
def samp(g, e=eps):
    return g(e, torch.zeros(len(e), dtype=torch.long, device=DEV), torch.ones(len(e), device=DEV))


def st(z):
    p, r = precision_recall(z, real)
    share = float((lum(decode(z, bs=64)) < THR).float().mean())
    return dict(std_ratio=float(z.std(0).mean() / real.std(0).mean()), P=p, R=r, dark_share=share)


stats, tiles = {"partition": part}, {}
for arm in ("std", "clrg"):
    gs = [load_gen(RUN / arm / f"client{d}" / "ckpt_final.pt", DEV)[0] for d in range(4)]
    sds = [{k: v.clone() for k, v in g.state_dict().items()} for g in gs]
    m4 = avg_state(sds)
    sub = {k: ((4 * m4[k] - sds[3][k]) / 3 if m4[k].is_floating_point() else m4[k]) for k in m4}
    m3 = avg_state(sds[:3])
    models = {f"client{i}": sds[i] for i in range(4)}; models.update(avg4=m4, sub3=sub, avg3=m3)
    w_max = max(float((sub[k] - m3[k]).abs().max()) for k in m3 if m3[k].is_floating_point())
    out = {}
    for name, sd in models.items():
        g = copy.deepcopy(gs[0]); g.load_state_dict(sd); out[name] = (g, samp(g))
        stats[f"{arm}_{name}"] = st(out[name][1]); record("cr_new_unlearn", f"cat_{arm}_{name}", **stats[f"{arm}_{name}"])
        print(f"{arm:5s} {name:8s} std {stats[f'{arm}_{name}']['std_ratio']:.3f} P {stats[f'{arm}_{name}']['P']:.3f} "
              f"R {stats[f'{arm}_{name}']['R']:.3f} dark share {stats[f'{arm}_{name}']['dark_share']:.3f}", flush=True)
    sd_mem = float(np.mean([float((y - y.mean(0)).pow(2).mean()) for _, y in [out[f"client{i}"] for i in range(4)]])) ** .5
    diff = out["sub3"][1] - out["avg3"][1]
    d = dict(sub_vs_retrain_wmax=w_max, sub_vs_retrain_outmax=float(diff.abs().max()),
             sub_vs_retrain_outrel=float(diff.pow(2).mean().sqrt() / sd_mem), sd_member=sd_mem)
    lg = lambda v: float(np.log10(v)) if v > 0 else -99.0      # record() rounds to 6 decimals: also store log10
    stats[f"{arm}_identity"] = d
    record("cr_new_unlearn", f"cat_{arm}_identity", **d, **{f"{a}_log10": lg(b) for a, b in d.items() if a.startswith("sub_vs")})
    print(arm, d, flush=True)
    tiles[arm] = np.stack([u8(decode(samp(out[n][0], eps_tile))) for n in ("client3", "avg4", "sub3", "avg3")])
    del gs, out; torch.cuda.empty_cache()
np.savez(RUN / "tiles.npz", **{f"tiles_{a}": t for a, t in tiles.items()})
(RUN / "stats.json").write_text(json.dumps(stats, indent=1)); print("wrote", RUN / "tiles.npz", flush=True)
