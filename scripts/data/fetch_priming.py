#!/usr/bin/env python3
"""Fetch Priming's pinned release assets with the multi-connection downloader.

Reads the official manifests in third_party/priming/old/releases and fetches every file that
is not already present, at its pinned revision, with sha256 checks (see fetch.py). Afterwards run
the official `scripts/download_assets.py --group G --root ROOT`: it skips files that already
match and writes the hub refs that timm needs offline.

Usage:
    python scripts/data/fetch_priming.py --root $CLRG_DATA/priming_imagenet \
        --groups posttraining conversion [--workers 64]
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

import fetch
from fetch import HF, Item

RELEASES = Path(__file__).resolve().parents[2] / "third_party/priming/old/releases"


def rows(groups):
    out = [r for r in json.loads((RELEASES / "encoders.json").read_text())["files"]
           if set(groups) & set(r["groups"])]
    if "dataset" in groups:
        rel = json.loads((RELEASES / "dataset.json").read_text())
        out += [dict(r, kind="hub_file", repo_id=rel["repo_id"], repo_type="dataset",
                     revision=rel["revision"], filename=r["path"]) for r in rel["files"]]
    return out


def item(r, root: Path) -> Item:
    if r["kind"] == "url":
        url = r["url"]
    else:
        pre = "/datasets" if r.get("repo_type") == "dataset" else ""
        url = f"{HF}{pre}/{r['repo_id']}/resolve/{r['revision']}/{r['filename']}"
    return Item(url, root / r["path"], r["bytes"], r["sha256"])


def pool(items, root: Path, workers: int) -> None:
    missing = [it for it in items if not (it.dest.exists() and it.dest.stat().st_size == it.size)]
    print(f"{len(items)} files, {len(missing)} to fetch, {sum(i.size for i in missing) / 1e9:.2f} GB", flush=True)
    stop, sess = threading.Event(), fetch.session()
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers))
    nchunks = lambda it: max(1, -(-it.size // fetch.CHUNK))
    done, t0 = 0, time.time()
    with ThreadPoolExecutor(workers) as ex:
        for it in missing:
            it.dest.parent.mkdir(parents=True, exist_ok=True)
            it.dest.with_name(it.dest.name + ".parts").mkdir(exist_ok=True)
        futs = {ex.submit(fetch.fetch_chunk, sess, it, i, stop): it for it in missing for i in range(nchunks(it))}
        left = {id(it): nchunks(it) for it in missing}
        try:
            for f in as_completed(futs):
                it = futs[f]
                done += f.result()
                left[id(it)] -= 1
                if left[id(it)] == 0:
                    fetch.assemble(it)
                    print(f"  ok {it.dest.relative_to(root)} ({done / 1e9:.2f} GB new, "
                          f"{done / max(time.time() - t0, 1) / 1e6:.1f} MB/s)", flush=True)
        except BaseException:
            stop.set()
            raise
    print("complete", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--groups", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=64)
    a = p.parse_args()
    root = a.root.expanduser().resolve()
    pool([item(r, root) for r in rows(a.groups)], root, a.workers)


if __name__ == "__main__":
    main()
