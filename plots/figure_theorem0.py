"""Figure 7: the collapse law in 2-D (no training, no data)."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import BLUE, ORANGE, GREEN, GREY, save  # noqa: E402
mpl.rcParams.update({"axes.grid": False})

rng = np.random.default_rng(3)
n = 130
eps = rng.normal(size=(n, 2))
# Brenier-type radial map onto a ring of radius R: T(e) = e * (R/|e|) (monotone radial)
R = 2.2


def T(e):
    r = np.linalg.norm(e, axis=1, keepdims=True)
    return e / r * (R + 0.22 * rng.normal(size=(len(e), 1)))


x1 = T(eps)          # generator 1: T
x2 = -x1             # generator 2: T∘(−id) — same marginal (ring is symmetric)
xm = 0.5 * x1 + 0.5 * x2   # pointwise average = 0

fig, axs = plt.subplots(1, 3, figsize=(11.4, 4.2), sharex=True, sharey=True,
                        layout="constrained")
panels = [(x1, BLUE, r"(a) $G_1 = T$", ""),
          (x2, GREEN, r"(b) $G_2 = T\circ(-\mathrm{id})$", ""),
          (xm, ORANGE, r"(c) $\frac{1}{2}(G_1{+}G_2)$", "")]
for ax, (x, col, ttl, sub) in zip(axs, panels):
    # noise cloud + arrows
    ax.scatter(eps[:, 0], eps[:, 1], s=8, color=GREY, alpha=0.45, zorder=2)
    for i in range(0, n, 3):
        ax.annotate("", xy=x[i], xytext=eps[i],
                    arrowprops=dict(arrowstyle="->", lw=0.55, color=col, alpha=0.4))
    ax.scatter(x[:, 0], x[:, 1], s=13, color=col, zorder=5)
    ax.set_title(ttl)
    ax.set_xlim(-3.4, 3.4); ax.set_ylim(-3.4, 3.4)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#d8d8d2")
# every mark is explained in CAPTIONS.md, not pinned inside the panels
save(fig, "fig7_theorem0")
