"""Story figure: the noise-to-sample coupling on a 2-D ring, measured (not drawn).

Data: a ring (radius 1, radial std 0.05). Two generators of each kind are trained apart (different seeds) with a multi-bandwidth
RBF-MMD loss, then merged by averaging their weights.
  Standard: MLP 2-256-256-2 (SiLU), all weights trained, different init seeds.
  CLRG:     G(eps) = mu + Sigma^{1/2} eps + W phi(eps), phi = 2-layer ReLU random features from a public seed (D = 256, as in merge_mmd_train.py), W init 0;
            mu, Sigma are the data moments; runs differ only in their noise/data minibatches.
Every sample is coloured by the noise that produced it (hue = angle of eps, lightness = radius), so a panel shows the coupling.
Outputs: results/story_coupling2d.json, cr_story_coupling2d.{pdf,png}. Usage: python cr_story_coupling2d.py [--plot-only]
"""
import colorsys
import json
import sys

import numpy as np
import torch
import torch.nn as nn

from style_cr import FULL, PAL, ROOT, save, setup

sys.path.insert(0, str(ROOT / "tools"))
from record import record  # noqa: E402

RES = ROOT / "results" / "story_coupling2d.json"
NPZ = ROOT / "outputs" / "camera_ready" / "story_coupling2d.npz"
R0, RSTD, D, STEPS, B = 1.0, 0.05, 256, 3000, 1024
dev = "cuda" if torch.cuda.is_available() else "cpu"


def ring(n, g):
    t = torch.rand(n, generator=g) * 2 * np.pi
    r = R0 + RSTD * torch.randn(n, generator=g)
    return torch.stack([r * torch.cos(t), r * torch.sin(t)], 1)


def mmd(x, y, bw=(0.02, 0.05, 0.1, 0.2, 0.5, 1.0)):
    xy = torch.cat([x, y]); d2 = torch.cdist(xy, xy).pow(2)
    k = sum(torch.exp(-d2 / (2 * s * s)) for s in bw)
    n = len(x)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


class MLP(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(2, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))

    def forward(s, e):
        return s.f(e)


class CLRG(nn.Module):
    def __init__(s, mu, L):
        super().__init__()
        g = torch.Generator().manual_seed(0)                                  # public seed, shared by every run
        s.register_buffer("w1", torch.randn(D, 2, generator=g) / 2 ** 0.5); s.register_buffer("b1", torch.randn(D, generator=g) * 0.1)
        s.register_buffer("w2", torch.randn(D, D, generator=g) / D ** 0.5); s.register_buffer("b2", torch.randn(D, generator=g) * 0.1)
        s.register_buffer("mu", mu); s.register_buffer("L", L)
        s.W = nn.Parameter(torch.zeros(2, D))

    def forward(s, e):
        h = torch.relu(torch.relu(e @ s.w1.T + s.b1) @ s.w2.T + s.b2)          # phi as in merge_mmd_train.py
        return s.mu + e @ s.L.T + h @ s.W.T


def train(m, seed):
    g = torch.Generator().manual_seed(1000 + seed)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(STEPS):
        x = ring(B, g).to(dev); e = torch.randn(B, 2, generator=g).to(dev)
        loss = mmd(m(e), x); opt.zero_grad(); loss.backward(); opt.step()
    return m


def average(a, b, m):
    sd = {k: (a.state_dict()[k] + b.state_dict()[k]) / 2 for k in a.state_dict()}
    m.load_state_dict(sd); return m


def stats(x):
    r = np.linalg.norm(x, axis=1)
    return dict(off_ring=float(np.mean(np.abs(r - R0))), kept_var=float(x.var(0).sum() / (R0 ** 2 + RSTD ** 2)))   # ring total variance


def compute():
    xr = ring(200000, torch.Generator().manual_seed(7))
    mu = xr.mean(0); L = torch.linalg.cholesky(torch.cov(xr.T))
    eps = torch.randn(4000, 2, generator=torch.Generator().manual_seed(123)).to(dev)
    out, js = {"eps": eps.cpu().numpy()}, {}
    for name, make in [("standard", lambda s: (torch.manual_seed(s), MLP())[1]), ("clrg", lambda s: CLRG(mu, L))]:
        m1, m2 = (train(make(s).to(dev), s) for s in (1, 2))
        mm = average(m1, m2, make(9).to(dev))
        with torch.no_grad():
            for k, m in (("g1", m1), ("g2", m2), ("avg", mm)):
                out[f"{name}_{k}"] = m(eps).cpu().numpy()
        js[name] = {k: stats(out[f"{name}_{k}"]) for k in ("g1", "g2", "avg")}
        js[name]["pair_dist"] = float(np.linalg.norm(out[f"{name}_g1"] - out[f"{name}_g2"], axis=1).mean())
    NPZ.parent.mkdir(parents=True, exist_ok=True); np.savez(NPZ, **out)
    for name, v in js.items():
        record("story_coupling2d", name, pair_dist=v["pair_dist"], **{f"{k}_{m}": v[k][m] for k in ("g1", "g2", "avg") for m in v[k]})
    print(json.dumps(js, indent=2))


def colours(eps):
    ang = (np.arctan2(eps[:, 1], eps[:, 0]) / (2 * np.pi)) % 1
    rad = np.clip(np.linalg.norm(eps, axis=1) / 2.5, 0, 1)
    return np.array([colorsys.hls_to_rgb(h, 0.72 - 0.32 * r, 0.85) for h, r in zip(ang, rad)])


def plot():
    import matplotlib.pyplot as plt
    setup()
    z = np.load(NPZ); r = json.loads(RES.read_text()); c = colours(z["eps"])
    js = {a: {"avg": {"off_ring": r[f"{a}.avg_off_ring"], "kept_var": r[f"{a}.avg_kept_var"]}} for a in ("standard", "clrg")}
    t = np.linspace(0, 2 * np.pi, 400)
    fig = plt.figure(figsize=(FULL, 2.62))
    gs = fig.add_gridspec(2, 5, width_ratios=[1.6, 0.05, 1, 1, 1], hspace=0.06, wspace=0.05,
                          left=0.005, right=0.93, top=0.90, bottom=0.01)
    ax = fig.add_subplot(gs[:, 0]); ax.scatter(*z["eps"].T, s=1.6, c=c, lw=0, rasterized=True)
    ax.set(xlim=(-2.7, 2.7), ylim=(-2.7, 2.7), aspect="equal", xticks=[], yticks=[]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(r"Noise $\varepsilon$ (colour marks each $\varepsilon$)", fontsize=9.5, pad=3)
    rows = [("standard", "Standard", PAL["standard"]), ("clrg", "CLRG", PAL["clrg"])]
    cols = [("g1", r"Run 1"), ("g2", r"Run 2"), ("avg", r"Weight average")]
    for i, (key, lab, col) in enumerate(rows):
        for j, (k, title) in enumerate(cols):
            a = fig.add_subplot(gs[i, 2 + j]); x = z[f"{key}_{k}"]
            a.fill_between(np.cos(t), 0, 0, color="none")
            for rr in (R0 - 2 * RSTD, R0 + 2 * RSTD):
                a.plot(rr * np.cos(t), rr * np.sin(t), color="0.82", lw=0.5)
            a.scatter(*x.T, s=1.3, c=c, lw=0, rasterized=True)
            a.set(xlim=(-1.45, 1.45), ylim=(-1.45, 1.45), aspect="equal", xticks=[], yticks=[]); a.grid(False)
            for s in a.spines.values(): s.set_color(col if k == "avg" else "0.75"); s.set_visible(True); s.set_linewidth(0.8 if k == "avg" else 0.5)
            if i == 0: a.set_title(title, fontsize=9.5, pad=3)
            if j == 0: a.set_ylabel(lab, color=col, fontsize=9.5, labelpad=3)
            if k == "avg":
                st = js[key]["avg"]
                for y, lab_, v in ((0.68, "Kept var.", st["kept_var"]), (0.32, "Off-ring", st["off_ring"])):
                    a.text(1.05, y + 0.07, lab_, transform=a.transAxes, ha="left", va="center", fontsize=8.5, color=col)
                    a.text(1.05, y - 0.07, rf"\textbf{{{v:.2f}}}", transform=a.transAxes, ha="left", va="center", fontsize=9.5, color=col)
    save(fig, "cr_story_coupling2d")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        compute()
    plot()
