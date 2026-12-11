"""The diversity floor on real generators: spread kept by the weight average (fraction of member sd) vs the floor
sqrt((1+(k-1)rho)/k) - Delta. Points on or above the diagonal satisfy the bound; on it = the bound is tight.
Floors below 0 are vacuous and drawn at 0. Reads results/{law_across,coupling_law,floor_real}.json only."""
import math

import matplotlib.pyplot as plt

from style import OUT, BLUE, ORANGE, GREEN, GREY, VERMILLION
from results import R

DOMAINS = ["ffhq", "cat", "dog", "wild", "metfaces"]
lw = lambda arm: [(max(math.sqrt(R("law_across", f"{d}/{arm}.law")) - R("law_across", f"{d}/{arm}.gap"), 0),
                   math.sqrt(max(R("law_across", f"{d}/{arm}.weight"), 0))) for d in DOMAINS]
cl = lambda runs: [(math.sqrt(R("coupling_law", f"{r}.law")) - R("coupling_law", f"{r}.gap"),
                    math.sqrt(R("coupling_law", f"{r}.weight"))) for r in runs]
real = [(max(R("floor_real", f"{g}.floor"), 0), R("floor_real", f"{g}.kept_sd")) for g in ("AB", "AD", "ADCE")]
S = [("CLRG (5 domains)", lw("clrg"), BLUE, "o"),
     ("tangent updates, 133M generator", cl(["tangent-iid4", "tangent-iid8", "tangent-niid4"]), GREEN, "s"),
     ("fine-tunes of a shared parent, 133M generator", cl(["ordinary-iid4", "ordinary-niid4", "ordinary-dog4"]), ORANGE, "^"),
     ("independent networks (5 domains)", lw("std"), GREY, "v"),
     ("public StyleGAN2s trained apart", real, VERMILLION, "X")]
fig, ax = plt.subplots(figsize=(7.2, 7.2))
ax.plot([0, 1.03], [0, 1.03], color="#b5b5bb", lw=2, zorder=1)
for name, pts, c, m in S:
    ax.scatter(*zip(*pts), s=120, marker=m, color=c, edgecolor="white", linewidth=1.2, zorder=3, label=name)
ax.set_xlim(-0.03, 1.04); ax.set_ylim(-0.03, 1.04); ax.set_aspect("equal")
ax.set_xlabel("guaranteed floor"); ax.set_ylabel("spread kept by the weight average")
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=1, frameon=False, fontsize=13)
fig.subplots_adjust(left=0.14, right=0.97, top=0.98, bottom=0.33)
fig.savefig(OUT / "fig_floor.pdf"); fig.savefig(OUT / "fig_floor.png", dpi=200)
print("  fig_floor", min(y - x for _, p, *_ in S for x, y in p))
