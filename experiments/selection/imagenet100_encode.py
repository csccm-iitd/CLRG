#!/usr/bin/env python3
"""Encode ImageNet-100 to SD-VAE f8 latents at 128px.

Output (AE-dir format + FID reference):
    <out>/train_latents.npy   [N, 1024]  (4x16x16 flattened, SD scale 0.18215)
    <out>/train_labels.npy
    <out>/test_latents.npy / test_labels.npy   (validation split)
    <out>/fid_ref/*.png       validation images at 128px (FID reference)
    <out>/vae_id.json

Usage:
    python experiments/selection/imagenet100_encode.py --out outputs/selection/in100/sdvae128
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def center_crop_resize(img: Image.Image, size: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("outputs/selection/in100/sdvae128"))
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--vae", default="stabilityai/sd-vae-ft-mse", help="HF id or local dir (e.g. $CLRG_DATA/vae/sd-vae-ft-mse)")
    p.add_argument("--data-dir", default="", help="local parquet copy of clane9/imagenet-100 (e.g. $CLRG_DATA/imagenet100/data)")
    p.add_argument("--fid-ref-n", type=int, default=5000)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    from datasets import load_dataset
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(args.vae).to(device).eval()
    for q in vae.parameters():
        q.requires_grad_(False)
    scale = 0.18215

    if args.data_dir:                      # same dataset, read from a local parquet copy
        d = Path(args.data_dir)
        ds = load_dataset("parquet", data_files={"train": sorted(map(str, d.glob("train-*.parquet"))),
                                                 "validation": sorted(map(str, d.glob("validation-*.parquet")))})
    else:
        ds = load_dataset("clane9/imagenet-100", cache_dir="data/hf_cache")
    splits = [("train", ds["train"]), ("test", ds["validation"])]

    for split, data in splits:
        zs, ys = [], []
        buf = []
        n = len(data)
        for i in range(n):
            ex = data[i]
            x = np.asarray(center_crop_resize(ex["image"], args.size), dtype=np.float32) / 127.5 - 1.0
            buf.append(torch.from_numpy(x).permute(2, 0, 1))
            ys.append(int(ex["label"]))
            if len(buf) == args.batch or i == n - 1:
                xb = torch.stack(buf).to(device)
                with torch.no_grad():
                    z = vae.encode(xb).latent_dist.sample() * scale
                zs.append(z.reshape(z.shape[0], -1).cpu().numpy().astype(np.float32))
                buf = []
            if i % 10000 == 0:
                print(f"{split}: {i}/{n}", flush=True)
        z = np.concatenate(zs)
        np.save(args.out / f"{split}_latents.npy", z)
        np.save(args.out / f"{split}_labels.npy", np.array(ys, dtype=np.int64))
        print(f"{split}: {z.shape}, std={z.std():.3f}", flush=True)

    # FID reference: validation images at 128px
    ref = args.out / "fid_ref"
    ref.mkdir(exist_ok=True)
    val = ds["validation"]
    idx = np.random.default_rng(0).permutation(len(val))[: args.fid_ref_n]
    for j, i in enumerate(idx):
        center_crop_resize(val[int(i)]["image"], args.size).save(ref / f"{j:05d}.png")
        if j % 1000 == 0:
            print(f"fid_ref: {j}/{len(idx)}", flush=True)
    (args.out / "vae_id.json").write_text(json.dumps({"vae": args.vae, "scale": scale, "size": args.size}))
    print("ENCODE DONE", flush=True)


if __name__ == "__main__":
    main()
