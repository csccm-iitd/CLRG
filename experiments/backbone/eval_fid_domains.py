"""FID of decoded Drift-B samples against real AFHQ images of the same domain (clean-fid, 256px).

Usage: eval_fid_domains.py --npz a.npz [b.npz ...] --labels 281 207 --domains cat dog
Each npz holds latents z [N,32,32,4] and labels y; samples of label L are scored against domain D.
"""
from __future__ import annotations
import argparse, io, os, shutil, tempfile, sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decode_latents import decode  # noqa: E402
from encode_domains import SOURCES  # noqa: E402
from cleanfid import fid  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402

CACHE = Path(os.environ.get("CLRG_SCRATCH", "outputs/scratch")) / "clrg_fid_domains"


def real_dir(domain, n=5000):
    d = CACHE / f"real_{domain}"
    if d.exists() and len(list(d.glob("*.png"))) >= min(n, 1000):
        return d
    d.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(SOURCES[domain]()):
        if i >= n:
            break
        Image.open(io.BytesIO(b)).convert("RGB").resize((256, 256), Image.BICUBIC).save(d / f"{i:05d}.png")
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", nargs="+"); p.add_argument("--labels", nargs="+", type=int)
    p.add_argument("--domains", nargs="+")
    p.add_argument("--kid", action="store_true", help="also report KID (small real sets, e.g. sketch_cat)")
    a = p.parse_args()
    for f in a.npz:
        d = np.load(f); z, y = d["z"].astype(np.float32), d["y"]
        for lab, dom in zip(a.labels, a.domains):
            imgs = decode(z[y == lab])
            tmp = Path(tempfile.mkdtemp(dir=CACHE))
            for i, im in enumerate(imgs):
                Image.fromarray(im).save(tmp / f"{i:05d}.png")
            s = fid.compute_fid(str(tmp), str(real_dir(dom)), mode="clean", num_workers=8, verbose=False)
            np.random.seed(0)                 # clean-fid KID draws subsets from numpy's global RNG
            k = f"  KID {fid.compute_kid(str(tmp), str(real_dir(dom)), mode='clean', num_workers=8, verbose=False):.4f}" \
                if a.kid else ""
            record("drift_fid", f"{Path(f).stem}/{dom}/n{len(imgs)}", fid=s, **({"kid": float(k.split()[-1])} if a.kid else {}))
            print(f"{Path(f).name:32s} {dom:5s} n={len(imgs)} FID {s:7.2f}{k}", flush=True)
            shutil.rmtree(tmp)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    main()
