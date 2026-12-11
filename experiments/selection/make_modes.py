"""Mode labels for the same-class heterogeneity experiments (Table A7, Fig. 2).

Per class, k-means with M modes on the training latents gives `train_modes.npy`;
held-out latents get the nearest centroid (`test_modes.npy`). For the conflict
sweep, `client_assign_rho{r}.npy` assigns each training sample to client
`true mode` with probability 1-r and to a uniformly random client with
probability r, so client m trains on a r-blend of mode m (r=1 is an IID shard).
All files are written next to the latents in the AE directory.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ae-dir", type=Path, required=True)
    p.add_argument("--modes", type=int, default=3)
    p.add_argument("--rhos", type=float, nargs="*", default=[0.25, 0.5, 0.75])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    tz, ty = np.load(a.ae_dir / "train_latents.npy"), np.load(a.ae_dir / "train_labels.npy")
    vz, vy = np.load(a.ae_dir / "test_latents.npy"), np.load(a.ae_dir / "test_labels.npy")
    tm, vm = np.zeros(len(tz), np.int64), np.zeros(len(vz), np.int64)
    for c in range(int(ty.max()) + 1):
        km = KMeans(a.modes, n_init=10, random_state=a.seed).fit(tz[ty == c])
        tm[ty == c] = km.labels_
        vm[vy == c] = km.predict(vz[vy == c])
    np.save(a.ae_dir / "train_modes.npy", tm)
    np.save(a.ae_dir / "test_modes.npy", vm)
    rng = np.random.default_rng(a.seed)
    for r in a.rhos:
        swap = rng.random(len(tm)) < r
        assign = np.where(swap, rng.integers(0, a.modes, len(tm)), tm)
        np.save(a.ae_dir / f"client_assign_rho{r}.npy", assign)
    print("mode sizes:", np.bincount(tm), "| wrote rho files:", a.rhos)


if __name__ == "__main__":
    main()
