"""Figure style for the paper.

Large serif text, thick lines and markers, legends below the axes and no explanatory text
inside the plots (that belongs in the captions). Figures are drawn at ~7 in width and scaled
to the column in LaTeX, so 17 pt here prints at ~8 pt in a single column.
Vector PDF (Type-42 fonts) plus 300-dpi PNG in outputs/figures/paper.
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "experiments" / "selection"))
sys.path.insert(0, str(ROOT / "references" / "base"))

# Okabe-Ito (colour-blind safe)
BLUE, ORANGE, GREEN, PINK, GREY = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#7a7a72"
VERMILLION, SKY, YELLOW = "#D55E00", "#56B4E9", "#F0E442"

BASE = 17
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": BASE,
    "axes.titlesize": BASE + 1, "axes.labelsize": BASE + 2,
    "xtick.labelsize": BASE - 1, "ytick.labelsize": BASE - 1,
    "legend.fontsize": BASE - 1,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e2", "grid.linewidth": 0.9,
    "axes.axisbelow": True,
    "lines.linewidth": 2.8, "lines.markersize": 9, "errorbar.capsize": 4,
    "figure.dpi": 140, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def bottom_legend(fig, handles, labels, ncol=3, pad=0.08):
    """Legend below the axes; handles passed explicitly so the order is fixed."""
    fig.legend(handles, labels, loc="outside lower center", ncol=ncol,
               frameon=False, handlelength=1.5, columnspacing=1.1,
               handletextpad=0.5, borderaxespad=0.0)
    try:
        fig.get_layout_engine().set(h_pad=pad, hspace=pad)
    except AttributeError:
        pass


def save(fig, name, tight=False):
    if tight:
        fig.tight_layout(pad=0.3)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  {name}")
