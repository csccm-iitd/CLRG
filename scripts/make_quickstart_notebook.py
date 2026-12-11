#!/usr/bin/env python3
"""Writes notebooks/quickstart.ipynb: collapse vs composition on a 2-D toy, CPU, no downloads, a few minutes.
Run: python scripts/make_quickstart_notebook.py && jupyter nbconvert --execute --inplace notebooks/quickstart.ipynb"""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# From Collapse to Composition: quickstart

Two generators trained **independently** on the same data, then **averaged in weight space**.
Standard networks collapse; CLRG generators compose, because averaging their weights *is* averaging their functions.

CPU only, no downloads, about three minutes. Everything below uses the repository's own `CLRG` class."""),
code("""import sys, copy, torch, matplotlib.pyplot as plt
sys.path[:0] = ["..", "../references/base", "../experiments/selection"]
from merge_mmd_train import CLRG, mmd2, bures_sqrt
from mnist.models import MLPGenerator
torch.manual_seed(0)"""),
md("""## Data: a ring of eight Gaussians
One class, two dimensions. A good generator must cover all eight modes."""),
code("""def ring(n, g=None):
    k = torch.randint(0, 8, (n,), generator=g)
    a = k * (2 * torch.pi / 8)
    return torch.stack([a.cos(), a.sin()], 1) * 2 + 0.15 * torch.randn(n, 2, generator=g)

data = ring(20000, torch.Generator().manual_seed(1))
bws = [0.1, 0.25, 0.5, 1.0, 2.0]                    # MMD kernel bandwidths, shared by every client
lbl = lambda n: torch.zeros(n, dtype=torch.long)"""),
md("""## Train two independent models of each kind
Different initial seeds and different data orders: nothing is shared during training except, for CLRG,
the public specification (feature seed and the data's mean and covariance)."""),
code("""def train(g, seed, steps=1500, lr=2e-3):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam([p for p in g.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        x = g(torch.randn(512, 2, generator=gen), lbl(512), torch.ones(512))
        y = data[torch.randint(0, len(data), (512,), generator=gen)]
        loss = mmd2(x, y, bws); opt.zero_grad(); loss.backward(); opt.step()
    return g

def standard(seed):
    torch.manual_seed(seed)
    return MLPGenerator(num_classes=1, noise_dim=2, latent_dim=2, hidden_dim=128, num_layers=3)

def clrg(seed):
    g = CLRG(num_classes=1, noise_dim=2, latent_dim=2, feat_width=512, feat_seed=0)   # shared public seed
    g.set_reference_bures(data.mean(0)[None], bures_sqrt(torch.cov(data.T))[None])    # shared public moments
    return g

std = [train(standard(s), seed=s) for s in (1, 2)]
crg = [train(clrg(s), seed=s) for s in (1, 2)]"""),
md("""## Average the weights"""),
code("""def average(models):
    out = copy.deepcopy(models[0]); sds = [m.state_dict() for m in models]
    out.load_state_dict({k: sum(s[k].float() for s in sds) / len(sds) for k in sds[0]})
    return out

@torch.no_grad()
def sample(g, n=3000):
    return g(torch.randn(n, 2, generator=torch.Generator().manual_seed(7)), lbl(n), torch.ones(n))

rows = {"Standard": std + [average(std)], "CLRG": crg + [average(crg)]}
fig, ax = plt.subplots(2, 3, figsize=(10, 6.6), sharex=True, sharey=True)
for i, (name, ms) in enumerate(rows.items()):
    for j, (m, title) in enumerate(zip(ms, ["model 1", "model 2", "weight average"])):
        s = sample(m)
        ax[i, j].scatter(*data[:3000].T, s=1, c="0.85"); ax[i, j].scatter(*s.T, s=1, c="#0072B2" if i else "#D55E00")
        ax[i, j].set_title(f"{name}: {title}" if j else f"{name}: {title}"); ax[i, j].set_aspect("equal")
plt.xlim(-3.5, 3.5); plt.ylim(-3.5, 3.5); plt.tight_layout()"""),
md("""## Why: the coupling
Both kinds of model learn the same *distribution*, but standard networks map a given noise vector to unrelated points.
The variance kept by an average of $k$ models is $(1+(k-1)\\bar\\rho)/k$, where $\\bar\\rho$ is the correlation of the
members' outputs on the same noise (Theorem 2)."""),
code("""@torch.no_grad()
def report(name, a, b, avg):
    x, y, z = (sample(m) for m in (a, b, avg))
    x, y, z = (t - t.mean(0) for t in (x, y, z))
    rho = float((x * y).sum() / (x.norm() * y.norm()))
    kept = float(z.pow(2).sum() / ((x.pow(2).sum() + y.pow(2).sum()) / 2))
    gap = float((z - (x + y) / 2).norm() / x.norm())
    print(f"{name:9s} rho {rho:+.3f}   law {(1 + rho) / 2:.3f}   kept by the weight average {kept:.3f}   |weight avg - output avg| {gap:.1e}")

report("Standard", *rows["Standard"]); report("CLRG", *rows["CLRG"])"""),
md("""CLRG's weight average equals the output average to floating-point precision, so it keeps exactly what the law
predicts. The standard average is far from both models: collapse.

Note the price: CLRG's frozen random features bend the Gaussian reference into the ring but do not separate its eight
modes as sharply as a trained network. Exact merging requires a model affine in its trainable parameters (Theorem 3),
and that limits expressivity. The paper discusses when this trade-off is worth it.

**Next:** `scripts/reproduce_tables.sh` reproduces the paper's tables from released checkpoints, and `tools/verify.py`
checks every number."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "quickstart.ipynb"
out.parent.mkdir(exist_ok=True); nbf.write(nb, out); print("wrote", out)
