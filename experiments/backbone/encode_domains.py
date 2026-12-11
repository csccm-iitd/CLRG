"""Encode AFHQv2 (cat/dog/wild), CelebA-HQ, FFHQ-256 and small style domains (style_domains/*) to SD-VAE (ft-mse) latents at 256px,
in Drift-B's convention: BHWC, scaled by 0.18215. Output: <out>/<domain>.npy (float16)."""
from __future__ import annotations
import argparse, glob, io, os
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, torch
from diffusers import AutoencoderKL
from PIL import Image

DS = Path(os.environ.get("CLRG_DATA", "data"))
VAE = DS / "vae/sd-vae-ft-mse"


def afhq(label):
    for f in sorted(glob.glob(str(DS / "afhqv2/data/*.parquet"))):
        t = pq.read_table(f)
        for im, y in zip(t.column("image").to_pylist(), t.column("label").to_pylist()):
            if y == label:
                yield im["bytes"]


def parquet_images(pattern):
    for f in sorted(glob.glob(str(DS / pattern), recursive=True)):
        t = pq.read_table(f)
        col = [c for c in t.column_names if c in ("image", "img")][0]
        for im in t.column(col).to_pylist():
            yield im["bytes"]


def folder(name, flip=True):
    """Images of a small style domain (style_domains/<name>/), centre-cropped to a square;
    with flip, each image is also yielded mirrored (doubles a few-hundred-image domain)."""
    for f in sorted((DS / "style_domains" / name).iterdir()):
        im = Image.open(f).convert("RGB"); w, h = im.size; s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        for m in ([im, im.transpose(Image.FLIP_LEFT_RIGHT)] if flip else [im]):
            b = io.BytesIO(); m.save(b, format="PNG"); yield b.getvalue()


SOURCES = {"cat": lambda: afhq(0), "dog": lambda: afhq(1), "wild": lambda: afhq(2),
           "celebahq": lambda: parquet_images("celebahq256/**/*.parquet"),
           "ffhq256": lambda: parquet_images("ffhq256/**/*.parquet"),
           "sketch_cat": lambda: folder("sketch_cat"), "art_dog": lambda: folder("art_dog")}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domains", nargs="+", default=["cat", "dog", "wild"])
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "outputs/backbone/latents"))
    p.add_argument("--max", type=int, default=0)
    p.add_argument("--bs", type=int, default=64)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKL.from_pretrained(VAE).cuda().eval()
    for dom in a.domains:
        zs, buf = [], []

        def flush():
            x = torch.from_numpy(np.stack(buf)).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
            z = vae.encode(x).latent_dist.sample() * 0.18215
            zs.append(z.permute(0, 2, 3, 1).half().cpu().numpy()); buf.clear()
        n = 0
        for b in SOURCES[dom]():
            im = Image.open(io.BytesIO(b)).convert("RGB").resize((256, 256), Image.BICUBIC)
            buf.append(np.asarray(im)); n += 1
            if len(buf) == a.bs:
                flush()
            if a.max and n >= a.max:
                break
        if buf:
            flush()
        z = np.concatenate(zs); np.save(out / f"{dom}.npy", z)
        print(dom, z.shape, "std %.3f" % z.astype(np.float32).std(), flush=True)


if __name__ == "__main__":
    main()
