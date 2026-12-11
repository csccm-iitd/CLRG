#!/usr/bin/env python3
"""A sharp fixed latent space for the StyleGAN2 experiments: the 512-d W space of the frozen public StyleGAN2-ADA FFHQ-256
generator (third_party/stylegan2-ada-pytorch, weights from scripts/data/fetch.py stylegan2_ffhq256).

`build`: data = W codes w = mapping(z), z ~ N(0, I), truncation psi = 1 (no truncation); 60k train / 10k test,
saved in the AE-dir layout merge_mmd_train.py reads (train/test_latents.npy, labels all 0).
`decode(w)`: frozen synthesis network, constant noise, -> images in [0, 1].
Model: env SG_MODEL = ffhq256 (default) or afhqcat (NVIDIA's AFHQ-cat 512 px; latents in outputs/selection/afhqcat_sg2w).
"""
from __future__ import annotations
import argparse, os, pickle, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "stylegan2-ada-pytorch"))
MODEL = os.environ.get("SG_MODEL", "ffhq256")
PKL = Path(os.environ.get("CLRG_DATA", ROOT / "data")) / "stylegan2" / f"{MODEL}.pkl"
OUT = ROOT / "outputs" / "selection" / {"ffhq256": "ffhq_sg2w"}.get(MODEL, f"{MODEL}_sg2w")
_G = {}


def load_G(dev):
    if dev not in _G:
        from torch_utils.ops import upfirdn2d, bias_act    # no ninja here: use the reference (pure torch) ops
        upfirdn2d._inited = bias_act._inited = True; upfirdn2d._plugin = bias_act._plugin = None
        with open(PKL, "rb") as f:
            _G[dev] = pickle.load(f)["G_ema"].to(dev).eval().requires_grad_(False)
    return _G[dev]


@torch.no_grad()
def decode(w, dev="cuda", bs=32):
    G = load_G(dev); out = []
    for i in range(0, len(w), bs):
        ws = w[i:i + bs].to(dev).float()[:, None].repeat(1, G.num_ws, 1)
        out.append(((G.synthesis(ws, noise_mode="const") + 1) / 2).clamp(0, 1).cpu())
    return torch.cat(out)


@torch.no_grad()
def build(n_train=60000, n_test=10000, seed=0, dev="cuda"):
    G = load_G(dev); OUT.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(device=dev).manual_seed(seed)
    w = torch.cat([G.mapping(torch.randn(5000, G.z_dim, device=dev, generator=g), None, truncation_psi=1.0)[:, 0]
                   for _ in range((n_train + n_test) // 5000)]).cpu().numpy().astype(np.float32)
    np.save(OUT / "train_latents.npy", w[:n_train]); np.save(OUT / "train_labels.npy", np.zeros(n_train, np.int64))
    np.save(OUT / "test_latents.npy", w[n_train:]); np.save(OUT / "test_labels.npy", np.zeros(n_test, np.int64))
    print(f"wrote {OUT}: train {n_train}, test {n_test}, dim {w.shape[1]}, mean norm {np.linalg.norm(w, axis=1).mean():.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["build"])
    a = p.parse_args()
    build()
