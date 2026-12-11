"""Fig. 1 and gallery caption statistics for the SG2-W figures (same measurement as plots/make_sg2_figure.py), recorded as cr_fig1_stats.
Usage: CUDA_VISIBLE_DEVICES=0 python cr_fig1_stats.py DOM ; DOM in cat dog wild metfaces ffhq.
2000 samples (noise seed 4242) of each generator vs 2000 held-out W codes: std ratio (mean per-dim std of samples / of held-out codes),
precision / recall (k = 5) in W. Members = mean over the 4 members; avg = weight average of the 4.
"""
import copy, os, sys, types
from pathlib import Path
DOM = sys.argv[1]
os.environ["SG_MODEL"] = {"cat": "afhqcat", "dog": "afhqdog", "wild": "afhqwild", "metfaces": "metfaces", "ffhq": "ffhq256"}[DOM]
sys.modules.setdefault("ot", types.ModuleType("ot"))
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base")); sys.path.insert(0, str(ROOT / "experiments" / "selection"))
from merge_eval import load_gen, avg_state
from precision_recall import precision_recall
from stylegan_latents import OUT as AE
sys.path.insert(0, str(ROOT / "tools")); from record import record  # noqa: E402
DEV = "cuda"; RUN = ROOT / "outputs/selection/sg2w_models" / DOM
real = torch.from_numpy(np.load(AE / "test_latents.npy")[:2000]).float().to(DEV)
eps = torch.randn(2000, 512, generator=torch.Generator().manual_seed(4242)).to(DEV)
def samp(g):
    with torch.no_grad():
        return g(eps, torch.zeros(len(eps), dtype=torch.long, device=DEV), torch.ones(len(eps), device=DEV))
def st(z):
    p, r = precision_recall(z, real); return float(z.std(0).mean() / real.std(0).mean()), p, r
for arm in ("std", "clrg"):
    gs = [load_gen(RUN / arm / f"refdi_ds{d}" / "ckpt_final.pt", DEV)[0] for d in range(4)]
    avg = copy.deepcopy(gs[0]); avg.load_state_dict(avg_state([{k: v.clone() for k, v in g.state_dict().items()} for g in gs]))
    m = np.mean([st(samp(g)) for g in gs], 0); a = st(samp(avg))
    print(DOM, arm, *m, *a, flush=True)
    record("cr_fig1_stats", f"{DOM}.{arm}", member_std=m[0], member_P=m[1], member_R=m[2], avg4_std=a[0], avg4_P=a[1], avg4_R=a[2])
