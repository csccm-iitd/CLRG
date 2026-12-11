"""Figure 6: the shared-parameter conflict phase diagram, from results/phase_diagram.json
(experiments/selection/conflict_phase_diagram.py)."""
import numpy as np
import matplotlib.pyplot as plt

from style import BLUE, ORANGE, GREEN, GREY, save
from results import R

RHO = [1.0, 0.75, 0.5, 0.25, 0.0]                           # shared fraction; conflict = 1 - rho
conflict = np.array([1 - r for r in RHO])
mix_ent = np.array([R("phase_diagram", f"rho{r:.2f}.mix_ent") for r in RHO])   # (A) mixture
avg_ent = np.array([R("phase_diagram", f"rho{r:.2f}.avg_ent") for r in RHO])   # (B) weight average
kdist = np.array([R("phase_diagram", f"rho{r:.2f}.kdist") for r in RHO])       # (D) K-metric head distance
POOLED_ENT = R("phase_diagram", "pooled.ent")                                  # (C)
LW, MS, MEW = 3.0, 9.5, 1.4
plt.rcParams.update({"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20,
                     "xtick.labelsize": 17, "ytick.labelsize": 17, "legend.fontsize": 16})

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.7), constrained_layout=True)

# (a) mode coverage: the operators
h_c = ax.axhline(POOLED_ENT, color=GREY, ls=":", lw=2.0)
h_a, = ax.plot(conflict, mix_ent, "-o", color=GREEN, lw=LW, ms=MS, mec="white", mew=MEW, zorder=5)
h_b, = ax.plot(conflict, avg_ent, "-o", color=ORANGE, lw=LW, ms=MS, mec="white", mew=MEW, zorder=5)
ax.set_xlabel("shared-parameter conflict\n" r"$1-\rho$")
ax.set_ylabel("mode-mass entropy\n(higher is better)")
ax.set_ylim(0.25, 1.18)
ax.set_title("(a) One-round aggregation")

# (b) the data-free diagnostic
h_e = ax2.axhline(kdist[0], color=GREY, ls=":", lw=2.0)
h_d, = ax2.plot(conflict, kdist, "-o", color=BLUE, lw=LW, ms=MS, mec="white", mew=MEW, zorder=5)
ax2.set_xlabel("shared-parameter conflict\n" r"$1-\rho$")
ax2.set_ylabel("$K$-metric\nhead distance")
ax2.set_title("(b) Data-free diagnostic")

# One shared legend below both panels; column-major order so the grid reads A B C / D E.
fig.legend([h_a, h_d, h_b, h_e, h_c],
           ["(A) mixture aggregation", "(D) $K$-metric (no data)", "(B) weight average",
            "(E) IID noise floor", "(C) centralized (pooled)"],
           loc="outside lower center", ncol=3, frameon=False,
           handlelength=1.7, columnspacing=2.2, handletextpad=0.5)
fig.get_layout_engine().set(h_pad=0.12, hspace=0.12)
save(fig, "fig6_phase_diagram")
