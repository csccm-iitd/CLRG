"""Non-IID clients for the federation test: split AFHQ cats (the order of outputs/backbone/latents/cat.npy)
into K appearance groups by k-means on the colour of the central crop (fur colour: mean RGB + luminance std).
Writes latents/cat_modes{K}.npy (group per image) and a contact sheet per group for inspection."""
import io, sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_domains import afhq  # noqa: E402

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
DOM = sys.argv[2] if len(sys.argv) > 2 else "cat"; LABEL = {"cat": 0, "dog": 1, "wild": 2}[DOM]
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "outputs/backbone/latents"
feats, thumbs = [], []
for b in afhq(LABEL):
    im = Image.open(io.BytesIO(b)).convert("RGB").resize((128, 128))
    c = np.asarray(im)[32:96, 32:96].reshape(-1, 3) / 255.0; lum = c @ [0.299, 0.587, 0.114]
    feats.append([*c.mean(0), lum.std()]); thumbs.append(np.asarray(im.resize((48, 48))))
X = np.asarray(feats); X = (X - X.mean(0)) / X.std(0)
rng = np.random.default_rng(0); best = None
for _ in range(10):                       # k-means, 10 restarts
    C = X[rng.choice(len(X), K, replace=False)]
    for _ in range(100):
        a = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.stack([X[a == k].mean(0) for k in range(K)])
    J = ((X - C[a]) ** 2).sum()
    if best is None or J < best[0]:
        best = (J, a.copy())
a = best[1]; order = np.argsort([np.asarray(feats)[a == k, :3].mean() for k in range(K)])   # dark -> light
a = np.argsort(order)[a]
assert len(a) == len(np.load(OUT / f"{DOM}.npy", mmap_mode="r"))
np.save(OUT / f"{DOM}_modes{K}.npy", a)
print("group sizes", np.bincount(a, minlength=K).tolist())
sheet = np.concatenate([np.concatenate([thumbs[i] for i in np.where(a == k)[0][:16]], 1) for k in range(K)], 0)
Image.fromarray(sheet).save(OUT / f"{DOM}_modes{K}.png")
