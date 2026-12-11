#!/usr/bin/env python3
"""P4-scale: one-round federated CLRG at ImageNet-100, SD-VAE latents d=1024,
100 classes, 25 clients x 4 disjoint classes. Disjoint classes -> distinct
per-class heads -> the merge is exact block composition (Theorem 2 regime).

Metrics: mean per-class EMD (merged vs pooled vs reference), variance ratio,
and a MEMORIZATION check (fraction of generated samples within copy_thr of a
TRAIN point vs the same for held-out test nearest-neighbor distances) — known
risk for multi-bandwidth MMD in high-dim."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import load_gen, gen_samples, emd_quality, variance_ratio  # noqa
DEV = torch.device("cuda")
AE = ROOT / "outputs/selection/in100/sdvae128"
RUN = ROOT / "outputs/selection/in100_fed"
NCLI, PER = 25, 4


def main():
    tz = np.load(AE / "test_latents.npy"); ty = np.load(AE / "test_labels.npy")
    trz = np.load(AE / "train_latents.npy"); try_y = np.load(AE / "train_labels.npy")
    nc, d = int(ty.max()) + 1, tz.shape[1]
    eps = torch.randn(nc, 256, d, generator=torch.Generator().manual_seed(4242)).to(DEV)

    # assemble the one-round merge: class c's head comes from its owner (c//PER)
    merged = load_gen(RUN / "client_0" / "ckpt_final.pt", DEV)[0]
    for i in range(1, NCLI):
        gi = load_gen(RUN / f"client_{i}" / "ckpt_final.pt", DEV)[0]
        for c in range(i * PER, (i + 1) * PER):
            merged.W.data[c] = gi.W.data[c]
        del gi
    ref = load_gen(RUN / "client_0" / "ckpt_final.pt", DEV)[0]
    ref.W.data.zero_()

    def report(name, g):
        s = gen_samples(g, eps)
        q = emd_quality(s, tz, ty); v = variance_ratio(s, tz, ty)
        record("in100", name.strip(), emd=q, var=v)
        print(f"  {name:24s} EMD {q:.2f}  var {v:.2f}")
        return q, s

    print(f"IN-100 one-round federated CLRG: {NCLI} clients x {PER} disjoint classes, d={d}")
    q_ref, _ = report("reference (untrained)", ref)
    q_mrg, s_m = report("one-round MERGE (25 cli)", merged)
    pooled_p = RUN / "pooled" / "ckpt_final.pt"
    if pooled_p.exists():
        pooled = load_gen(pooled_p, DEV)[0]
        q_pool, _ = report("pooled (centralized)", pooled)
        print(f"  residual-retention (merge vs pooled improvement): "
              f"{(q_ref - q_mrg) / (q_ref - q_pool) * 100:.0f}%")
    # single-client global quality (sanity: must be terrible outside its classes)
    g0 = load_gen(RUN / "client_0" / "ckpt_final.pt", DEV)[0]
    report("single client 0 (global)", g0)

    # memorization check on 10 spot-check classes
    print("memorization spot-check (10 classes):")
    rng = np.random.default_rng(0)
    cls = rng.choice(nc, 10, replace=False)
    cr, nn_te = [], []
    for c in cls:
        gc = s_m[c][:256].to(DEV)
        Ptr = torch.from_numpy(trz[try_y == c][:2000]).float().to(DEV)
        Pte = torch.from_numpy(tz[ty == c][:500]).float().to(DEV)
        d_tr = torch.cdist(gc, Ptr).min(1).values          # gen -> train NN
        d_te = torch.cdist(Pte, Ptr).min(1).values         # test -> train NN (null)
        thr = float(d_te.quantile(0.01))                   # 1% of held-out NN dists
        cr.append(float((d_tr < thr).float().mean()))
        nn_te.append(float(d_te.median()))
    record("in100", "memorization", copy_rate=np.mean(cr) * 100)
    print(f"  copy-rate @1%-test-NN-quantile: {np.mean(cr)*100:.2f}% "
          f"(null by construction ~1%); median test-NN {np.mean(nn_te):.1f}")


if __name__ == "__main__":
    main()
