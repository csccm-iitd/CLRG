"""Camera-ready figure style (AAAI-27): usetex + newtx, Type-42 fonts, final-size PDFs.

    from style_cr import setup, COL, FULL, save, PAL
    setup(); fig, ax = plt.subplots(figsize=(COL, 2.2)); ...; save(fig, "fig_name")

save() writes figures/<name>.pdf (vector) and figures/png/<name>.png (300 dpi, for the visual check).
"""
import os
from pathlib import Path
import matplotlib as mpl

TEX = Path.home() / "ss_work/tools/tinytex/.TinyTeX/bin/x86_64-linux"
os.environ["PATH"] = f"{TEX}:{os.environ['PATH']}"

ROOT = Path(__file__).resolve().parents[2]          # repository root
OUT = ROOT / "camera_ready_outputs" / "figures"
COL, FULL = 3.3, 7.0                                 # inches: one column, figure*
# Okabe-Ito; CLRG is always blue, the Standard generator always vermillion, references grey
PAL = dict(clrg="#0072B2", standard="#D55E00", orange="#E69F00", green="#009E73",
           pink="#CC79A7", sky="#56B4E9", yellow="#F0E442", grey="#7F7F7F", black="#000000")


def setup():
    mpl.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
        "font.family": "serif",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 8.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5, "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.linewidth": 0.4, "grid.alpha": 0.35,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def col():
    """One-column (3.3 in) sizes: tick 8, label 9, legend 8 (call after setup/setup2; full() reverts)."""
    mpl.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8})


def full():
    mpl.rcParams.update({"font.size": 8.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5, "legend.fontsize": 8.5,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})


def tag(ax, letter, y=1.04):
    """Panel tag (a), (b), ... centred above the panel."""
    ax.text(0.5, y, f"({letter})", transform=ax.transAxes, ha="center", va="bottom", fontsize=9)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "png").mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / "png" / f"{name}.png", dpi=300)
