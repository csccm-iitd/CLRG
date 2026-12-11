"""Which appearance groups does each model generate? Decoded samples are assigned to
the nearest cat_modes4 centroid (same colour features); reports group shares vs the real shares, the total-variation
distance to them, and the smallest group's share. Usage: group_shares.py a.npz [b.npz ...]"""
import io, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_domains import afhq  # noqa: E402
from decode_latents import decode  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]; LAT = ROOT / "outputs/backbone/latents"
DOM = os.environ.get("DOM", "cat"); LABEL = {"cat": 0, "dog": 1, "wild": 2}[DOM]


def feat(im):
    c = np.asarray(Image.fromarray(im).resize((128, 128)))[32:96, 32:96].reshape(-1, 3) / 255.0
    return [*c.mean(0), (c @ [0.299, 0.587, 0.114]).std()]


real = np.asarray([feat(np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))) for b in afhq(LABEL)])
mu, sd = real.mean(0), real.std(0); g = np.load(LAT / f"{DOM}_modes4.npy")
C = np.stack([((real[g == k] - mu) / sd).mean(0) for k in range(4)])
assign = lambda F: (((F - mu) / sd)[:, None] - C[None]).__pow__(2).sum(-1).argmin(1)
pr = np.bincount(assign(real), minlength=4) / len(real)
print("real (nearest-centroid) shares", np.round(pr, 3).tolist())
for f in sys.argv[1:]:
    z = np.load(f)["z"].astype(np.float32)
    F = np.asarray([feat(im) for im in decode(z)])
    p = np.bincount(assign(F), minlength=4) / len(F)
    print(f"{Path(f).name:16s} shares {np.round(p, 3).tolist()}  TV {0.5 * np.abs(p - pr).sum():.3f}  min/real "
          f"{(p / pr).min():.2f}", flush=True)
