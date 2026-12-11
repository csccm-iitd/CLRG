"""Why averaging collapses: model 1 | model 2 | weight average of 4, same noise everywhere.

Rows: Standard (independent MLPs: the two models give different cats for the same noise -> the average is one ghost cat)
and CLRG (coupled: both give the same cat per noise -> the average keeps it). AFHQ-cat StyleGAN2 W space
(sg2w_models/cat), decoded by the frozen synthesis network; each panel a 2x2 grid at native 512 px.
"""
import os
import sys

import torch
import matplotlib.pyplot as plt

os.environ.setdefault("SG_MODEL", "afhqcat")
from style import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(ROOT / "experiments" / "selection"))
from merge_eval import load_gen, avg_state  # noqa: E402
from stylegan_latents import decode  # noqa: E402

DEV = "cuda"
M = os.environ["SG_MODEL"]; TAG = "metfaces" if M == "metfaces" else M.replace("afhq", "")
RUN = ROOT / "outputs" / "selection" / f"sg2w_models/{TAG}"
BLUE, RED = "#0072B2", "#D55E00"
R = C = 2


@torch.no_grad()
def panels(arm, eps):
    gs = [load_gen(RUN / arm / f"refdi_ds{d}" / "ckpt_final.pt", DEV)[0] for d in range(4)]
    avg = load_gen(RUN / arm / "refdi_ds0" / "ckpt_final.pt", DEV)[0]
    avg.load_state_dict(avg_state([{k: v.clone() for k, v in g.state_dict().items()} for g in gs]))
    f = lambda g: decode(g(eps, torch.zeros(len(eps), dtype=torch.long, device=DEV),
                           torch.ones(len(eps), device=DEV))).permute(0, 2, 3, 1).numpy()
    return [f(gs[0]), f(gs[1]), f(avg)]


def main():
    eps = torch.randn(R * C, 512, generator=torch.Generator().manual_seed(11)).to(DEV)
    P = [panels("std", eps), panels("clrg", eps)]
    px = P[0][0].shape[1]; dpi = 300 * px // 256; pad = 4 * px // 256   # native pixels, same print size
    s, g = px / dpi, pad / dpi
    pw = C * s + (C - 1) * g; ph = R * s + (R - 1) * g
    lm, tm, gap, vg, bl = 0.42, 0.36, 0.14, 0.42, 0.30
    FW = lm + 3 * pw + 2 * gap + 0.08; FH = tm + 2 * ph + vg + bl
    fig = plt.figure(figsize=(FW, FH), dpi=dpi)
    for i in range(2):
        yb = FH - tm - (i + 1) * ph - i * vg
        for j in range(3):
            xl = lm + j * (pw + gap) + (0.06 if j == 2 else 0)
            for k in range(R * C):
                r, c = divmod(k, C)
                ax = fig.add_axes([(xl + c * (s + g)) / FW, (yb + (R - 1 - r) * (s + g)) / FH, s / FW, s / FH])
                ax.imshow(P[i][j][k], interpolation="none"); ax.set_axis_off()
            if i == 0:
                fig.text((xl + pw / 2) / FW, (FH - tm + 0.07) / FH, ["model 1", "model 2", "weight average"][j],
                         ha="center", va="bottom", fontsize=11, fontweight="bold")
            if j == 2:
                o = 0.03
                fig.patches.append(plt.Rectangle(((xl - o) / FW, (yb - o) / FH), (pw + 2 * o) / FW, (ph + 2 * o) / FH,
                                                 transform=fig.transFigure, fill=False, lw=2.2, ec=RED if i == 0 else BLUE))
                fig.text((xl + pw / 2) / FW, (yb - 0.07) / FH, ["collapses", "stays diverse"][i], ha="center",
                         va="top", fontsize=11, fontweight="bold", color=RED if i == 0 else BLUE)
        fig.text((lm / 2) / FW, (yb + ph / 2) / FH, ["Standard", "CLRG (ours)"][i], ha="center", va="center",
                 rotation=90, fontsize=11, fontweight="bold", color=BLUE if i == 1 else "black")
    out = ROOT / "outputs" / "figures" / "paper" / f"fig_coupling_{TAG}"
    fig.savefig(f"{out}.png", dpi=dpi); fig.savefig(f"{out}.pdf", dpi=dpi)
    print(f"  {out.name}")


if __name__ == "__main__":
    main()
