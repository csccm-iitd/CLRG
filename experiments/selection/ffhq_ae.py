#!/usr/bin/env python3
"""FFHQ-128 ConvAE: 3x128x128 <-> latent_dim, plus latent encoding.

Unconditional (labels all zero). Produces the same artifact layout as the
MNIST/CIFAR pipelines so `drifting_coupling_dynamics.py` and the analysis
scripts run unchanged. Split: by sorted filename, first 65k train / rest test
(official FFHQ thumbnails are 70k pngs in nested folders).

Usage:
    python experiments/selection/ffhq_ae.py --latent-dim 256 --epochs 30 \
        --data-root data/ffhq --run-root outputs/selection/ffhq/ae_d256 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image


class FFHQDataset(Dataset):
    def __init__(self, files: list[Path]):
        self.files = files
        self.tf = transforms.ToTensor()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        img = Image.open(self.files[i]).convert("RGB")
        return self.tf(img), 0


class FFHQConvAE(nn.Module):
    """3x128x128 -> latent_dim -> 3x128x128."""

    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        chans = [3, 64, 128, 256, 512, 512]  # 128 -> 64 -> 32 -> 16 -> 8 -> 4
        enc: list[nn.Module] = []
        for cin, cout in zip(chans[:-1], chans[1:]):
            enc += [nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.ReLU(inplace=True)]
        enc += [nn.Flatten(), nn.Linear(512 * 4 * 4, 1024), nn.ReLU(inplace=True), nn.Linear(1024, latent_dim)]
        self.encoder = nn.Sequential(*enc)
        dec: list[nn.Module] = [
            nn.Linear(latent_dim, 1024), nn.ReLU(inplace=True),
            nn.Linear(1024, 512 * 4 * 4), nn.ReLU(inplace=True),
            nn.Unflatten(1, (512, 4, 4)),
        ]
        rev = list(reversed(chans))  # 512,512,256,128,64,3
        for i, (cin, cout) in enumerate(zip(rev[:-1], rev[1:])):
            dec.append(nn.ConvTranspose2d(cin, cout, 3, stride=2, padding=1, output_padding=1))
            dec.append(nn.Sigmoid() if i == len(rev) - 2 else nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(*dec)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train FFHQ-128 ConvAE and encode latents.")
    p.add_argument("--latent-dim", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-root", type=Path, default=Path("data/ffhq"))
    p.add_argument("--run-root", type=str, default="outputs/selection/ffhq/ae")
    p.add_argument("--n-train", type=int, default=65000)
    p.add_argument("--save-every", type=int, default=10)
    return p.parse_args()


@torch.no_grad()
def encode_split(ae: FFHQConvAE, ds: Dataset, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)
    zs = []
    for imgs, _ in loader:
        zs.append(ae.encode(imgs.to(device)).cpu().numpy())
    z = np.concatenate(zs)
    return z, np.zeros(len(z), dtype=np.int64)


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    files = sorted(args.data_root.rglob("*.png"))
    if len(files) < 1000:
        raise SystemExit(f"only {len(files)} pngs under {args.data_root} — extraction incomplete?")
    train_ds = FFHQDataset(files[: args.n_train])
    test_ds = FFHQDataset(files[args.n_train:])
    print(f"FFHQ: {len(train_ds)} train / {len(test_ds)} test images")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.run_root, f"{ts}_latent{args.latent_dim}")
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "logs.jsonl")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    ae = FFHQConvAE(latent_dim=args.latent_dim).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=args.lr)
    print(f"FFHQConvAE: latent_dim={args.latent_dim}, params={sum(p.numel() for p in ae.parameters()):,}")
    print(f"Run dir: {run_dir}", flush=True)

    for epoch in range(1, args.epochs + 1):
        ae.train()
        tr_sum, tr_n = 0.0, 0
        for imgs, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            recon, _ = ae(imgs)
            loss = F.mse_loss(recon, imgs)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_sum += loss.item() * imgs.shape[0]
            tr_n += imgs.shape[0]
        ae.eval()
        te_sum, te_n = 0.0, 0
        with torch.no_grad():
            for imgs, _ in test_loader:
                imgs = imgs.to(device, non_blocking=True)
                recon, _ = ae(imgs)
                te_sum += F.mse_loss(recon, imgs).item() * imgs.shape[0]
                te_n += imgs.shape[0]
        rec = {"epoch": epoch, "train_loss": round(tr_sum / tr_n, 6), "test_loss": round(te_sum / te_n, 6)}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"Epoch {epoch}/{args.epochs}  train_loss={rec['train_loss']:.6f}  test_loss={rec['test_loss']:.6f}", flush=True)

        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt = {"model": ae.state_dict(), "latent_dim": args.latent_dim, "epoch": epoch, "test_loss": rec["test_loss"]}
            torch.save(ckpt, os.path.join(run_dir, f"ae_epoch{epoch}.pt"))
            if epoch == args.epochs:
                torch.save(ckpt, os.path.join(run_dir, "ae_final.pt"))
            with torch.no_grad():
                sample = next(iter(test_loader))[0][:16].to(device)
                recon, _ = ae(sample)
                save_image(torch.cat([sample, recon], dim=0), os.path.join(run_dir, f"recon_epoch{epoch}.png"), nrow=16)

    ae.eval()
    for split, ds in [("train", train_ds), ("test", test_ds)]:
        z, y = encode_split(ae, ds, device)
        np.save(os.path.join(run_dir, f"{split}_latents.npy"), z)
        np.save(os.path.join(run_dir, f"{split}_labels.npy"), y)
        print(f"{split}: latents {z.shape}, std={z.std():.3f}", flush=True)
    print(f"Saved: {os.path.join(run_dir, 'ae_final.pt')}", flush=True)
    # Downstream scripts read <run_root>/current; point it at the finished run.
    link = os.path.join(args.run_root, "current")
    if os.path.islink(link):
        os.remove(link)
    os.symlink(os.path.basename(run_dir), link)


if __name__ == "__main__":
    main()
