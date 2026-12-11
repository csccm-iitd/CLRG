"""Decode Drift-B / SD-VAE latents (BHWC, scaled by 0.18215) to an image grid."""
from __future__ import annotations
import argparse, os
from pathlib import Path
import numpy as np, torch
from diffusers import AutoencoderKL
from PIL import Image

VAE = Path(os.environ.get("CLRG_DATA", "data")) / "vae/sd-vae-ft-mse"


def decode(z, dev="cuda", bs=16):
    vae = AutoencoderKL.from_pretrained(VAE).to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(z), bs):
            x = torch.from_numpy(z[i:i + bs]).permute(0, 3, 1, 2).to(dev) / 0.18215
            out.append(((vae.decode(x).sample.clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def grid(imgs, cols):
    n, h, w, _ = imgs.shape; rows = (n + cols - 1) // cols
    g = np.full((rows * h, cols * w, 3), 255, np.uint8)
    for i, im in enumerate(imgs):
        g[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w] = im
    return Image.fromarray(g)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("npz"); p.add_argument("--cols", type=int, default=8)
    a = p.parse_args()
    imgs = decode(np.load(a.npz)["z"].astype(np.float32))
    out = Path(a.npz).with_suffix(".png"); grid(imgs, a.cols).save(out); print(out)
