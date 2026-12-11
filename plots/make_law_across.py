"""One law across scales: variance kept predicted by (1+(k-1)rho)/k vs variance kept by the WEIGHT average.
On the diagonal: weight averaging = function averaging. Below it: the gap between them destroys what the law allows.
Reads results/{law_across,head_survival,coupling_law,sg2_indep}.json only."""
import matplotlib.pyplot as plt

from style import OUT, BLUE, ORANGE, GREEN, PINK, GREY, VERMILLION
from results import R

DOMAINS = ["ffhq", "cat", "dog", "wild", "metfaces"]
lw = lambda arm: [(R("law_across", f"{d}/{arm}.law"), R("law_across", f"{d}/{arm}.weight")) for d in DOMAINS]
hs = lambda runs: [(R("head_survival", f"{r}.law"), R("head_survival", f"{r}.kept")) for r in runs]
cl = lambda runs: [(R("coupling_law", f"{r}.law"), R("coupling_law", f"{r}.weight")) for r in runs]
sg = [(R("sg2_indep", f"group/{g}.law"), R("sg2_indep", f"group/{g}.weight")) for g in ("AB", "AD", "ADCE")]
S = [("CLRG, StyleGAN2 latent spaces (5 domains)", lw("clrg"), BLUE, "o"),
     ("CLRG learned head (CIFAR)", hs(["merge_clrg128_w2048", "merge_clrg64pc_w2048"]), BLUE, "D"),
     ("tangent updates, 133M generator", cl(["tangent-iid4", "tangent-iid8", "tangent-niid4"]), GREEN, "s"),
     ("fine-tunes of a shared parent, 133M generator", cl(["ordinary-iid4", "ordinary-niid4", "ordinary-dog4"]), ORANGE, "^"),
     ("nonlinear head, independent init (CIFAR)", hs(["merge_mmd_bures128", "merge_bures64th"]), PINK, "P"),
     ("nonlinear head, shared init (CIFAR)", hs(["merge_bures128_sharedinit"]), PINK, "*"),
     ("independent networks, StyleGAN2 latent spaces", lw("std"), GREY, "v"),
     ("public StyleGAN2s trained apart", sg, VERMILLION, "X")]
fig, ax = plt.subplots(figsize=(7.2, 7.6))
ax.plot([0, 1.02], [0, 1.02], color="#b5b5bb", lw=2, zorder=1)
for name, pts, c, m in S:
    ax.scatter(*zip(*pts), s=120, marker=m, color=c, edgecolor="white", linewidth=1.2, zorder=3, label=name)
ax.set_xlim(0, 1.04); ax.set_ylim(-0.03, 1.04); ax.set_aspect("equal")
ax.set_xlabel(r"predicted kept, $(1+(k-1)\bar\rho)/k$"); ax.set_ylabel("kept by the weight average")
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=1, frameon=False, fontsize=13)
fig.subplots_adjust(left=0.13, right=0.97, top=0.98, bottom=0.42)
fig.savefig(OUT / "fig_law_across.pdf"); fig.savefig(OUT / "fig_law_across.png", dpi=200)
print("  fig_law_across")
