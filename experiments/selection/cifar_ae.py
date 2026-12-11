"""Convolutional autoencoder used to encode CIFAR-10 into latents."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image


class CifarConvAE(nn.Module):
    """3x32x32 -> latent_dim -> 3x32x32 convolutional autoencoder."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        # 3x32x32 -> 64x16x16 -> 128x8x8 -> 256x4x4 -> 4096 -> 512 -> latent
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256 * 4 * 4),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (256, 4, 4)),
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 3, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CIFAR-10 ConvAE and encode latents.")
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument("--run-root", type=str, default="outputs/selection/cifar/ae")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--fit-on", choices=["cifar10", "cifar100"], default="cifar10",
                   help="data the AE is trained on; cifar100 = a public encoder disjoint from the CIFAR-10 clients")
    return p.parse_args()


@torch.no_grad()
def encode_split(ae: CifarConvAE, ds, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
    zs, ys = [], []
    for imgs, labels in loader:
        zs.append(ae.encode(imgs.to(device)).cpu().numpy())
        ys.append(labels.numpy())
    return np.concatenate(zs), np.concatenate(ys)


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.run_root, f"{ts}_latent{args.latent_dim}")
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "logs.jsonl")

    tf = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.CIFAR10(root=args.data_root, train=True, download=True, transform=tf)
    test_ds = datasets.CIFAR10(root=args.data_root, train=False, download=True, transform=tf)
    fit_ds = train_ds if args.fit_on == "cifar10" else \
        datasets.CIFAR100(root=args.data_root, train=True, download=True, transform=tf)
    train_loader = DataLoader(fit_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    ae = CifarConvAE(latent_dim=args.latent_dim).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=args.lr)
    print(f"CifarConvAE: latent_dim={args.latent_dim}, params={sum(p.numel() for p in ae.parameters()):,}")
    print(f"Run dir: {run_dir}")

    for epoch in range(1, args.epochs + 1):
        ae.train()
        tr_sum, tr_n = 0.0, 0
        for imgs, _ in train_loader:
            imgs = imgs.to(device)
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
                imgs = imgs.to(device)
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
