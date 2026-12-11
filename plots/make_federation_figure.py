"""Federation on a frozen public one-step generator (Drift-B, ImageNet-256, cat 281).

K clients hold disjoint shards of AFHQ cats and each trains a tangent delta once; the server averages them
(one round, exact in function space). Columns: pretrained | client 1 | client 2 | one-round average of K |
all data (one client trained on the union). Rows: the first samples of seed 0; every column uses the same
noise (no selection). Native 256 px. Inputs: scripts/backbone/sample_fedfig.sh K.
Non-IID (K = niid): clients hold one appearance group each (cat_modes.py); columns: the four lone clients |
one-round average | all data.
Usage: make_federation_figure.py K|niid [ROWS]
"""
import sys

import numpy as np
import matplotlib.pyplot as plt

from style import ROOT

sys.path.insert(0, str(ROOT / "experiments" / "backbone"))
from decode_latents import decode  # noqa: E402


def main():
    K = sys.argv[1]; nr = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    D = ROOT / "outputs" / "backbone" / "runs" / "fedfig" / (K if K.startswith("niid") else f"k{K}")
    if K == "niid_dog":
        cols = [("c0", "darkest"), ("c1", "group 2"), ("c2", "group 3"), ("c3", "lightest"), ("avg", "average of 4"), ("pooled", "all data")]
    elif K in ("niid", "niid_nl"):
        cols = [("c0", "dark only"), ("c1", "tabby only"), ("c2", "bicolour only"), ("c3", "light only"),
                ("avg", "average of 4"), ("pooled", "all data")]
    else:
        frac = "½" if K == "2" else f"1/{K}"
        cols = [("pre", "pretrained"), ("c0", f"client 1 ({frac})"), ("c1", f"client 2 ({frac})"),
                ("avg", f"average of {K}"), ("pooled", "all data")]
    ja = [f for f, _ in cols].index("avg")
    ims = {f: decode(np.load(D / f"{f}.npz")["z"].astype(np.float32)[:nr]) for f, _ in cols}
    px, dpi, pad = 256, 200, 6
    lm, tm, cg = 0.05, 0.42, 0.14                        # inches; extra gap before the average column
    s = px / dpi; g = pad / dpi
    xs = [lm + j * (s + g) + (cg if j >= ja else 0) for j in range(len(cols))]
    FW = xs[-1] + s + 0.05; FH = tm + nr * s + (nr - 1) * g + 0.05
    fig = plt.figure(figsize=(FW, FH), dpi=dpi)
    for j, (f, title) in enumerate(cols):
        for r in range(nr):
            y = FH - tm - (r + 1) * s - r * g
            ax = fig.add_axes([xs[j] / FW, y / FH, s / FW, s / FH])
            ax.imshow(ims[f][r], interpolation="none"); ax.set_axis_off()
        fig.text((xs[j] + s / 2) / FW, (FH - tm + 0.08) / FH, title, ha="center", va="bottom", fontsize=14,
                 fontweight="bold" if f == "avg" else "normal", color="#0072B2" if f == "avg" else "black")
    out = ROOT / "outputs" / "figures" / "paper" / f"fig_federation_k{K}"
    fig.savefig(f"{out}.png", dpi=dpi); fig.savefig(f"{out}.pdf", dpi=dpi)
    print(f"  {out.name}")


if __name__ == "__main__":
    main()
