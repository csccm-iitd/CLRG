"""Collapse vs composition, 2x2 (Standard / CLRG x single model / weight average of 4),
with generators trained in the 512-d W space of the frozen public StyleGAN2-ADA FFHQ-256 decoder.

Data are W codes of its mapping network (psi = 1; experiments/selection/stylegan_latents.py); member i
trained on shard i:4 only (scripts/selection/train_sg2w.sh). Every panel uses the same Gaussian inputs (seed 11),
first samples, no selection, no truncation; decoded by the frozen synthesis network with constant noise.
Printed for the caption (2000 samples vs 2000 held-out codes): std ratio (mean per-dim std of samples /
of held-out codes), precision and recall (k=5) in W, for both arms and the same-reference control (resmlp)
and the Bures reference alone.
"""
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt

from style import ROOT

sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(ROOT / "experiments" / "selection"))
from merge_eval import load_gen, avg_state  # noqa: E402
from precision_recall import precision_recall  # noqa: E402
from stylegan_latents import decode, OUT as AE  # noqa: E402

DEV = torch.device("cuda")
CAT = os.environ.get("SG_MODEL") == "afhqcat"       # AFHQ-cat StyleGAN2 (512 px) instead of FFHQ-256
RUN = ROOT / "outputs" / "selection" / ("sg2w_models/cat" if CAT else "sg2w_models/ffhq")
ARMS = [("Standard", "std"), ("CLRG (ours)", "clrg")]
D, R, C = 512, 3, 3                                   # latent dim, image grid per panel
BLUE, RED = "#0072B2", "#D55E00"


def models(arm):
    gens = [load_gen(RUN / arm / f"refdi_ds{d}" / "ckpt_final.pt", DEV)[0] for d in range(4)]
    avg = load_gen(RUN / arm / "refdi_ds0" / "ckpt_final.pt", DEV)[0]
    avg.load_state_dict(avg_state([{k: v.clone() for k, v in g.state_dict().items()} for g in gens]))
    return gens, avg


@torch.no_grad()
def sample(g, eps):
    return g(eps, torch.zeros(len(eps), dtype=torch.long, device=DEV), torch.ones(len(eps), device=DEV))


@torch.no_grad()
def stats(z, real):
    sr = float(z.std(0).mean() / real.std(0).mean())
    p, r = precision_recall(z, real)
    return sr, p, r


def main():
    real = torch.from_numpy(np.load(AE / "test_latents.npy")[:2000]).float().to(DEV)
    eps_m = torch.randn(2000, D, generator=torch.Generator().manual_seed(4242)).to(DEV)
    for name, arm in ARMS + [("same-reference MLP", "resmlp")]:
        gens, avg = models(arm)
        mem = [stats(sample(g, eps_m), real) for g in gens]
        print(f"{name:20s} members std {np.mean([m[0] for m in mem]):.3f} P {np.mean([m[1] for m in mem]):.3f} "
              f"R {np.mean([m[2] for m in mem]):.3f} | average-of-4 std %.3f P %.3f R %.3f" % stats(sample(avg, eps_m), real),
              flush=True)
    ref = load_gen(RUN / "clrg" / "refdi_ds0" / "ckpt_final.pt", DEV)[0]
    ref.W.data.zero_()                                                   # the shared Bures reference alone
    print("reference alone      std %.3f P %.3f R %.3f" % stats(sample(ref, eps_m), real))

    eps = torch.randn(R * C, D, generator=torch.Generator().manual_seed(11)).to(DEV)
    panels = []
    for _, arm in ARMS:
        gens, avg = models(arm)
        panels.append([decode(sample(g, eps)).permute(0, 2, 3, 1).numpy() for g in (gens[0], avg)])
    px = panels[0][0].shape[1]; dpi = 300 * px // 256; pad = 4 * px // 256   # native pixels, same print size
    s, g = px / dpi, pad / dpi
    pw = C * s + (C - 1) * g; ph = R * s + (R - 1) * g
    lm, tm, gap, vg, bl = 0.42, 0.36, 0.14, 0.42, 0.30   # inches: row label, column title, gaps, verdict line
    FW = lm + 2 * pw + gap + 0.08; FH = tm + 2 * ph + vg + bl
    fig = plt.figure(figsize=(FW, FH), dpi=dpi)
    for i in range(2):
        yb = FH - tm - (i + 1) * ph - i * vg
        for j in range(2):
            xl = lm + j * (pw + gap)
            for k in range(R * C):
                r, c = divmod(k, C)
                ax = fig.add_axes([(xl + c * (s + g)) / FW, (yb + (R - 1 - r) * (s + g)) / FH, s / FW, s / FH])
                ax.imshow(panels[i][j][k], interpolation="none"); ax.set_axis_off()
            if i == 0:
                fig.text((xl + pw / 2) / FW, (FH - tm + 0.07) / FH, ["single model", "weight average of 4"][j],
                         ha="center", va="bottom", fontsize=11, fontweight="bold")
            if j == 1:
                o = 0.03
                fig.patches.append(plt.Rectangle(((xl - o) / FW, (yb - o) / FH), (pw + 2 * o) / FW, (ph + 2 * o) / FH,
                                                 transform=fig.transFigure, fill=False, lw=2.2, ec=RED if i == 0 else BLUE))
                fig.text((xl + pw / 2) / FW, (yb - 0.07) / FH, ["collapses", "stays diverse"][i], ha="center",
                         va="top", fontsize=11, fontweight="bold", color=RED if i == 0 else BLUE)
        fig.text((lm / 2) / FW, (yb + ph / 2) / FH, ARMS[i][0], ha="center", va="center", rotation=90,
                 fontsize=11, fontweight="bold", color=BLUE if i == 1 else "black")
    out = ROOT / "outputs" / "figures" / "paper" / ("fig_sg2_cat" if CAT else "fig_sg2")
    fig.savefig(f"{out}.png", dpi=dpi); fig.savefig(f"{out}.pdf", dpi=dpi)
    print(f"  {out.name}")


if __name__ == "__main__":
    main()
