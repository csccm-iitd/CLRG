#!/usr/bin/env python3
"""Do independently trained large generators collapse when weight-averaged?

Six public StyleGAN2-ADA FFHQ-256 generators with identical architecture, each trained from scratch by NVIDIA
(ffhq256 = res256-mirror-paper256-noaug; indep/ = the paper's Fig. 7c training-set sweep). Same z (seed 0) for
every model, psi = 1, constant noise. For members and their weight average (all G_ema tensors averaged):
rho_bar = mean pairwise correlation of centred outputs (images at 64 px), the law (1+(k-1)rho)/k vs the observed
variance ratio of the weight average and of the output average, and FID vs real FFHQ-256 (n images, clean-fid).
Groups: AB (independent initialisations), AD and ADCE (one shared initialisation; members differ in data size).
Usage: sg2_indep_merge.py [N]
"""
from __future__ import annotations
import copy, itertools, os, pickle, shutil, sys, tempfile
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "stylegan2-ada-pytorch"))
sys.path.insert(0, str(ROOT / "experiments" / "backbone"))
from eval_fid_domains import real_dir, CACHE  # noqa: E402
from cleanfid import fid  # noqa: E402

SG = Path(os.environ.get("CLRG_DATA", ROOT / "data")) / "stylegan2"
# indep/ffhq140k-paper256-noaug.pkl has the SAME weights as ffhq256.pkl (excluded). Initialisation (weight cosine of the
# mapping net): A, D, C, E share one init (cos 1.000); B has its own (cos 0.000) -> AB = independent pair; ADCE = shared init.
NAMES = {"A": SG / "ffhq256.pkl", "B": SG / "indep/ffhq140k-paper256-ada.pkl", "D": SG / "indep/ffhq70k-paper256-ada.pkl",
         "C": SG / "indep/ffhq30k-paper256-ada.pkl", "E": SG / "indep/ffhq10k-paper256-ada.pkl"}
GROUPS = ("AB", "AD", "ADCE")
DEV = "cuda"


def load(p):
    from torch_utils.ops import upfirdn2d, bias_act
    upfirdn2d._inited = bias_act._inited = True; upfirdn2d._plugin = bias_act._plugin = None
    with open(p, "rb") as f:
        return pickle.load(f)["G_ema"].to(DEV).eval().requires_grad_(False)


def average(gs):
    g = copy.deepcopy(gs[0]); sd = [x.state_dict() for x in gs]
    g.load_state_dict({k: sum(s[k].float() for s in sd) / len(sd) if sd[0][k].is_floating_point() else sd[0][k]
                       for k in sd[0]})
    return g


@torch.no_grad()
def sample(g, z, bs=50):
    return torch.cat([((g(z[i:i + bs], None, truncation_psi=1, noise_mode="const") + 1) / 2).clamp(0, 1).cpu()
                      for i in range(0, len(z), bs)])


def fid_of(x):
    tmp = Path(tempfile.mkdtemp(dir=CACHE))
    for i, im in enumerate((x.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)):
        Image.fromarray(im).save(tmp / f"{i:05d}.png")
    s = fid.compute_fid(str(tmp), str(real_dir("ffhq256")), mode="clean", num_workers=8, verbose=False)
    shutil.rmtree(tmp); return s


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    z = torch.randn(n, 512, generator=torch.Generator().manual_seed(0)).to(DEV)
    G = {k: load(p) for k, p in NAMES.items()}
    X = {k: sample(g, z) for k, g in G.items()}
    small = {k: F.avg_pool2d(x, 4).reshape(n, -1).double() for k, x in X.items()}
    c = {k: v - v.mean(0) for k, v in small.items()}
    for k in X:
        fm = fid_of(X[k]); record("sg2_indep", f"member/{k}", fid=fm)
        print(f"member {k} ({NAMES[k].stem}): FID {fm:.2f}", flush=True)
    out = ROOT / "outputs" / "selection" / "sg2_indep"; out.mkdir(parents=True, exist_ok=True)
    for grp in GROUPS:
        M = [c[k] for k in grp]; kk = len(M); v = np.mean([float((m ** 2).mean()) for m in M])
        rho = np.mean([float((a * b).mean() / ((a ** 2).mean() * (b ** 2).mean()).sqrt()) for a, b in itertools.combinations(M, 2)])
        xa = sample(average([G[k] for k in grp]), z)
        ca = F.avg_pool2d(xa, 4).reshape(n, -1).double(); ca = ca - ca.mean(0)
        fun = sum(M) / kk
        fa = fid_of(xa); record("sg2_indep", f"group/{grp}", rho=rho, law=(1 + (kk - 1) * rho) / kk, fun=float((fun ** 2).mean()) / v, weight=float((ca ** 2).mean()) / v, fid=fa)
        print(f"group {grp}: rho_bar {rho:.3f}  law {(1 + (kk - 1) * rho) / kk:.3f}  output-avg var ratio "
              f"{float((fun ** 2).mean()) / v:.3f}  weight-avg var ratio {float((ca ** 2).mean()) / v:.3f}  "
              f"weight-avg FID {fa:.2f}", flush=True)
        torch.save({"z": z[:16].cpu().clone(), "avg": xa[:16].clone(), **{k: X[k][:16].clone() for k in grp}}, out / f"samples_{grp}.pt")


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    main()
