"""Figures 9 (MDS of client heads under the K-metric) and 10 (mode anatomy), from results/headspace.npz
(written by experiments/selection/headspace_eval.py)."""
import numpy as np
import matplotlib.pyplot as plt

from style import BLUE, ORANGE, GREEN, GREY, VERMILLION as VERM, ROOT, bottom_legend, save

DATA = ROOT / "results" / "headspace.npz"


def fig9(D):
    X, rho, mode = D["X"], D["rho"], D["mode"]
    fig, ax = plt.subplots(figsize=(6.6, 4.8), layout="constrained")
    mode_cols = [BLUE, GREEN, VERM]
    for i in range(len(X)):
        conflict = 1 - rho[i]
        ax.scatter(X[i, 0], X[i, 1], s=70 + 220 * conflict, color=mode_cols[int(mode[i])],
                   alpha=0.35 + 0.6 * conflict, edgecolors="white", linewidths=1.2, zorder=5)
    handles = []
    for m in range(3):
        sel = np.where(mode == m)[0]
        sel = sel[np.argsort(-rho[sel])]
        h, = ax.plot(X[sel, 0], X[sel, 1], "-o", color=mode_cols[m], lw=1.8, ms=9,
                     alpha=0.75, mec="white", mew=1.2, zorder=3)
        handles.append(h)
    iid = X[rho == 1.0]
    h_iid = ax.scatter(iid[:, 0], iid[:, 1], s=150, facecolors="none", edgecolors=GREY,
                       linewidths=2.0, zorder=6)
    ax.set_xlim(X[:, 0].min() - 0.18, X[:, 0].max() + 0.18)
    ax.set_xlabel("MDS-1 ($K$-metric)"); ax.set_ylabel("MDS-2 ($K$-metric)")
    bottom_legend(fig, handles + [h_iid], ["mode 0", "mode 1", "mode 2", r"IID ($\rho=1$)"], ncol=4)
    save(fig, "fig9_headspace")


def fig10(D):
    data, dmode = D["data"], D["dmode"]
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 4.5), sharex=True, sharey=True, layout="constrained")
    mode_shades = ["#c9c9c2", "#a5a59c", "#7a7a72"]
    gen_h = []
    for ax, (key, col, ttl) in zip(axs, [("avg", ORANGE, "(a) weight average"),
                                         ("mix", GREEN, "(b) mixture"),
                                         ("pool", BLUE, "(c) pooled (centralized)")]):
        mode_h = []
        for m in range(3):
            P = data[dmode == m]
            mode_h.append(ax.scatter(P[:, 0], P[:, 1], s=9, color=mode_shades[m], alpha=0.55, zorder=2))
        G = D[key]
        gen_h.append(ax.scatter(G[:, 0], G[:, 1], s=14, color=col, alpha=0.7, zorder=5))
        ax.set_title(ttl)
        ax.set_xticks([]); ax.set_yticks([])
    bottom_legend(fig, mode_h + gen_h,
                  ["data mode 0", "data mode 1", "data mode 2", "weight average", "mixture", "pooled"], ncol=6)
    save(fig, "fig10_mode_anatomy")


if __name__ == "__main__":
    D = np.load(DATA)
    fig9(D); fig10(D)
