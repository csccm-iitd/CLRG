#!/usr/bin/env python3
"""Ensemble distillation baseline for FFHQ (two stages: sample, then retrain).

Stage 1: draw N latents from the equal mixture of the first four standard FFHQ generators (merge_ffhq_std/refdi_ds0-3)
and write them as a training set in the autoencoder-directory layout (held-out latents are the real test set).
Stage 2: train one standard generator on them with the same trainer and flags as the members.
Evaluated by ffhq_p4_eval.py ("distilled" row). Usage: ffhq_distill.py [--n 60000] [--gpu 0]
"""
import argparse, os, subprocess, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_eval import load_gen  # noqa: E402

S = ROOT / "outputs/selection"; AE = S / "ffhq/ae_d256/current"; OUT = S / "ffhq_distilled"


@torch.no_grad()
def sample_ensemble(n, dev="cuda"):
    gens = [load_gen(S / f"merge_ffhq_std/refdi_ds{i}/ckpt_final.pt", dev)[0] for i in range(4)]
    g = torch.Generator(device=dev).manual_seed(0); per = n // 4; out = []
    for m in gens:
        for i in range(0, per, 5000):
            b = min(5000, per - i)
            e = torch.randn(b, m.latent_dim if hasattr(m, "latent_dim") else 256, generator=g, device=dev)
            out.append(m(e, torch.zeros(b, dtype=torch.long, device=dev), torch.ones(b, device=dev)).float().cpu())
    return torch.cat(out).numpy()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--n", type=int, default=60000); p.add_argument("--gpu", default="0")
    a = p.parse_args()
    data = OUT / "data"; data.mkdir(parents=True, exist_ok=True)
    if not (data / "train_latents.npy").exists():
        z = sample_ensemble(a.n)
        np.save(data / "train_latents.npy", z); np.save(data / "train_labels.npy", np.zeros(len(z), np.int64))
        for f in ("test_latents.npy", "test_labels.npy"):
            (data / f).unlink(missing_ok=True); (data / f).symlink_to((AE / f).resolve())
    cmd = [sys.executable, str(Path(__file__).parent / "merge_mmd_train.py"), "--device", "cuda", "--steps", "4000", "--hidden-dim", "256",
           "--num-layers", "3", "--generator", "mlp", "--init-seed", "0", "--data-seed", "0", "--ae-dir", str(data), "--out-dir", str(OUT / "student")]
    subprocess.run(cmd, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu})


if __name__ == "__main__":
    main()
