#!/usr/bin/env python3
"""Resumable, multi-connection downloader for datasets and checkpoints.

The cluster proxy caps each TCP connection at ~150 kB/s but not the aggregate,
so every file is split into fixed-size byte ranges fetched by a shared pool of
connections. Each finished chunk is written to `<dest>.parts/<index>` with an
atomic rename, so an interrupted run resumes from the chunks already on disk.
A file is assembled, size-checked (and sha256-checked when the Hub provides a
hash) and only then marked complete.

Usage:
    python scripts/data/fetch.py [--root $CLRG_DATA] [--only cifar10 ffhq128] [--workers 64]
    python scripts/data/fetch.py --list
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
import shutil
import sys
import tarfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import requests

CHUNK = 16 * 1024 * 1024
HF = "https://huggingface.co"

# name -> list of sources, in download priority order (top first).
# ("hf", repo_id, repo_type, subdir, [allow patterns]) or ("url", url, relative dest)
MANIFEST: dict[str, list[tuple]] = {
    "cifar10": [("url", "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
                 "torchvision/cifar-10-python.tar.gz")],
    "ffhq128": [("hf", "nuwandaa/ffhq128", "dataset", "ffhq128", ["*.zip", "*.md"])],
    "sdvae": [("hf", "stabilityai/sd-vae-ft-mse", "model", "vae/sd-vae-ft-mse", ["*.json", "*.safetensors"]),
              ("hf", "stabilityai/sd-vae-ft-ema", "model", "vae/sd-vae-ft-ema", ["*.json", "*.safetensors"])],
    "drifting": [("hf", "Goodeat/drifting", "model", "drifting",
                  ["README.md", "models/gen/jax/latent_B_sota/*", "models/gen/jax/latent_L_sota/*",
                   "models/mae/jax/mae_latent_256/*"])],
    "imagenet_int8": [("hf", "cloneofsimo/imagenet.int8", "dataset", "imagenet_int8", None)],
    "imagenet100": [("hf", "clane9/imagenet-100", "dataset", "imagenet100", None)],
    "celebahq256": [("hf", "korexyz/celeba-hq-256x256", "dataset", "celebahq256", None)],
    "adm_ref_in256": [("url", "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/"
                       "imagenet/256/VIRTUAL_imagenet256_labeled.npz", "fid_refs/VIRTUAL_imagenet256_labeled.npz")],
    "tinyimagenet": [("hf", "zh-plus/tiny-imagenet", "dataset", "tinyimagenet", None)],
    "drifting_mae640": [("hf", "Goodeat/drifting", "model", "drifting", ["models/mae/jax/mae_latent_640/*"])],
    "afhqv2": [("hf", "huggan/AFHQv2", "dataset", "afhqv2", None)],
    # Priming Models (arXiv 2610.20331), used for the B-160 soup, and common benchmarks
    "priming_ckpt": [("hf", "jaykim1102/priming", "model", "priming",
                      ["checkpoints/priming_b_160.pth", "checkpoints/pretraining/priming_b_160.pth",
                       "checkpoints/priming_l_160.pth", "checkpoints/pretraining/priming_l_160.pth", "*.md"])],
    "cifar100": [("hf", "uoft-cs/cifar100", "dataset", "cifar100", None)],
    # torchvision layout; public AE data disjoint from the CIFAR-10 clients (cifar_ae.py --fit-on cifar100)
    "cifar100_tv": [("url", "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
                     "torchvision/cifar-100-python.tar.gz")],
    # frozen public decoder for the StyleGAN2 latent-space experiments (StyleGAN2-ADA FFHQ-256, NVIDIA Source Code License-NC)
    "stylegan2_ffhq256": [("url", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/"
                           "transfer-learning-source-nets/ffhq-res256-mirror-paper256-noaug.pkl", "stylegan2/ffhq256.pkl")],
    "stylegan2_ffhq256_indep": [  # independently trained, identical architecture (StyleGAN2-ADA paper, Fig. 7c)
        ("url", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/paper-fig7c-training-set-sweeps/ffhq140k-paper256-ada.pkl", "stylegan2/indep/ffhq140k-paper256-ada.pkl"),
        ("url", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/paper-fig7c-training-set-sweeps/ffhq70k-paper256-ada.pkl", "stylegan2/indep/ffhq70k-paper256-ada.pkl"),
        ("url", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/paper-fig7c-training-set-sweeps/ffhq30k-paper256-ada.pkl", "stylegan2/indep/ffhq30k-paper256-ada.pkl"),
        ("url", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/paper-fig7c-training-set-sweeps/ffhq10k-paper256-ada.pkl", "stylegan2/indep/ffhq10k-paper256-ada.pkl"),
        ("url", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/paper-fig7c-training-set-sweeps/ffhq140k-paper256-noaug.pkl", "stylegan2/indep/ffhq140k-paper256-noaug.pkl"),
    ],
    "stylegan2_afhqdog": [("url", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/afhqdog.pkl", "stylegan2/afhqdog.pkl")],
    "stylegan2_afhqwild": [("url", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/afhqwild.pkl", "stylegan2/afhqwild.pkl")],
    "stylegan2_metfaces": [("url", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metfaces.pkl", "stylegan2/metfaces.pkl")],
    "fid_inception": [("url", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt", "fid_refs/tmp/inception-2015-12-05.pt")],  # clean-fid loads it from $TMPDIR
    "stylegan2_afhqcat": [("url", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/afhqcat.pkl",
                           "stylegan2/afhqcat.pkl")],
    "ffhq256": [("hf", "merkol/ffhq-256", "dataset", "ffhq256", None)],
    "lsun_church": [("hf", "tglcourse/lsun_church_train", "dataset", "lsun_church", None)],
    "lsun_bedroom": [("hf", "pcuenq/lsun-bedrooms", "dataset", "lsun_bedroom", None)],
    # gated (auto-approve): accept terms on the HF page and `hf auth login` first; 258 GB
    "priming_imagenet": [("hf", "jaykim1102/priming", "dataset", "priming_imagenet", None)],
}


@dataclass
class Item:
    url: str
    dest: Path
    size: int
    sha256: str | None


def session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "clrg-fetch/1.0"
    tok = os.environ.get("HF_TOKEN")
    if not tok:                        # fall back to `hf auth login` (stored under $HF_HOME)
        from huggingface_hub import get_token
        tok = get_token()
    if tok:
        s.headers["Authorization"] = f"Bearer {tok}"
    return s


def hf_items(repo: str, rtype: str, subdir: str, pats, root: Path) -> list[Item]:
    from huggingface_hub import HfApi
    info = HfApi().repo_info(repo, repo_type=rtype, files_metadata=True)
    pre = "" if rtype == "model" else f"/{rtype}s"
    out = []
    for s in info.siblings:
        if s.rfilename.startswith(".") or (pats and not any(fnmatch.fnmatch(s.rfilename, p) for p in pats)):
            continue
        sha = s.lfs.sha256 if getattr(s, "lfs", None) else None
        out.append(Item(f"{HF}{pre}/{repo}/resolve/main/{s.rfilename}", root / subdir / s.rfilename,
                        s.size or 0, sha))
    return out


def url_item(url: str, rel: str, root: Path) -> Item:
    r = session().head(url, allow_redirects=True, timeout=60)
    r.raise_for_status()
    return Item(url, root / rel, int(r.headers["Content-Length"]), None)


def fetch_chunk(sess: requests.Session, it: Item, idx: int, stop: threading.Event) -> int:
    part = it.dest.with_name(it.dest.name + ".parts") / f"{idx:06d}"
    lo, hi = idx * CHUNK, min((idx + 1) * CHUNK, it.size) - 1
    if part.exists() and part.stat().st_size == hi - lo + 1:
        return 0
    for attempt in range(30):
        if stop.is_set():
            return 0
        try:
            tmp = part.with_suffix(".tmp")
            with sess.get(it.url, headers={"Range": f"bytes={lo}-{hi}"}, stream=True,
                          timeout=(30, 120), allow_redirects=True) as r:
                if r.status_code not in (200, 206):
                    raise IOError(f"HTTP {r.status_code}")
                if r.status_code == 200 and it.size > CHUNK:
                    raise IOError("server ignored Range")
                with open(tmp, "wb") as f:
                    for b in r.iter_content(1 << 20):
                        f.write(b)
            if tmp.stat().st_size != hi - lo + 1:
                raise IOError(f"short chunk {tmp.stat().st_size} != {hi - lo + 1}")
            tmp.rename(part)
            return hi - lo + 1
        except Exception as e:  # noqa: BLE001
            wait = min(60, 2 ** min(attempt, 6))
            print(f"  retry {it.dest.name}[{idx}] in {wait}s: {e}", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"chunk {idx} of {it.dest} failed permanently")


def assemble(it: Item) -> None:
    pdir = it.dest.with_name(it.dest.name + ".parts")
    n = max(1, -(-it.size // CHUNK))
    tmp = it.dest.with_name(it.dest.name + ".assembling")
    h = hashlib.sha256()
    with open(tmp, "wb") as out:
        for i in range(n):
            with open(pdir / f"{i:06d}", "rb") as f:
                while b := f.read(1 << 22):
                    out.write(b)
                    h.update(b)
    if tmp.stat().st_size != it.size:
        raise RuntimeError(f"size mismatch for {it.dest}")
    if it.sha256 and h.hexdigest() != it.sha256:
        shutil.rmtree(pdir)
        tmp.unlink()
        raise RuntimeError(f"sha256 mismatch for {it.dest}; parts deleted, rerun to refetch")
    tmp.rename(it.dest)
    shutil.rmtree(pdir)


def post_process(name: str, root: Path) -> None:
    if name in ("cifar10", "cifar100_tv"):
        stem = "cifar-10" if name == "cifar10" else "cifar-100"
        tgz = root / f"torchvision/{stem}-python.tar.gz"
        if not (root / f"torchvision/{stem}-{'batches-py' if name == 'cifar10' else 'python'}").exists():
            with tarfile.open(tgz) as t:
                t.extractall(root / "torchvision", filter="data")
    if name == "ffhq128":
        z = root / "ffhq128/thumbnails128x128.zip"
        if z.exists() and not (root / "ffhq128/thumbnails128x128").exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(root / "ffhq128")


def run(name: str, root: Path, workers: int) -> None:
    flag = root / f".done_{name}"
    if flag.exists():
        print(f"[{name}] already complete")
        return
    items: list[Item] = []
    for src in MANIFEST[name]:
        items += hf_items(*src[1:], root) if src[0] == "hf" else [url_item(src[1], src[2], root)]
    missing = [it for it in items if not (it.dest.exists() and it.dest.stat().st_size == it.size)]
    total = sum(it.size for it in missing)
    print(f"[{name}] {len(items)} files, {len(missing)} to fetch, {total / 1e9:.2f} GB", flush=True)
    stop = threading.Event()
    sess = session()
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers))
    done_bytes, t0 = 0, time.time()
    with ThreadPoolExecutor(workers) as ex:
        for it in missing:
            it.dest.parent.mkdir(parents=True, exist_ok=True)
            it.dest.with_name(it.dest.name + ".parts").mkdir(exist_ok=True)
        futs = {ex.submit(fetch_chunk, sess, it, i, stop): it
                for it in missing for i in range(max(1, -(-it.size // CHUNK)))}
        remaining = {id(it): max(1, -(-it.size // CHUNK)) for it in missing}
        try:
            for f in as_completed(futs):
                it = futs[f]
                done_bytes += f.result()
                remaining[id(it)] -= 1
                if remaining[id(it)] == 0:
                    assemble(it)
                    el = time.time() - t0
                    print(f"  ok {it.dest.relative_to(root)}  ({done_bytes / 1e9:.2f} GB new, "
                          f"{done_bytes / max(el, 1) / 1e6:.1f} MB/s)", flush=True)
        except BaseException:
            stop.set()
            raise
    post_process(name, root)
    flag.touch()
    print(f"[{name}] complete", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(os.environ.get("CLRG_DATA", "data")))
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.list:
        print("\n".join(MANIFEST))
        return
    a.root.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in a.only or MANIFEST:
        try:
            run(name, a.root, a.workers)
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] FAILED: {e}", flush=True)
            failed.append(name)
    if failed:
        print("failed:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()
