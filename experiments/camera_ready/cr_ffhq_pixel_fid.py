"""FFHQ d=256 pixel FID for the REGENERATED run (Table 2 deployment-choice arms).

Protocol (matches the submitted run, docs/RESULTS.md Table 14 FID addendum, except n):
  * clean-FID (cleanfid 'clean' extractor/resizer, in-memory, same code as realistic_merge_groups.py)
  * generated: n=5000 latents, fixed noise eps ~ N(0,I) seed 4242 (shape [1,n,256]), decoded with the
    LPIPS-sharpened decoder ae_decsharp.pt of outputs/selection/ffhq/ae_d256/current
  * real: the same decoder applied to the first n held-out test latents (decoded-real, isolates
    generator quality from AE reconstruction error); the real set is the full 5000 test latents.
  * k=4 merges, 5 runs per arm = all C(5,4)=5 four-model subsets of the 5 trained reps
      CLRG merge        : weight-average of refdi_ds{i}, merge_ffhq_clrg (w=2048)
      shared-init merge : weight-average of rep{i}, ffhq_stdsh
      output ensemble   : equal mixture (n/4 samples each) of the 4 std indep-init models of each subset,
                          merge_ffhq_std/refdi_ds{i}
      Bures reference   : CLRG refdi_ds{i} with W zeroed, one per rep (5 runs)
      distilled ens.    : single student (ffhq_distilled/student, distilled from the first 4 std models);
                          only ONE student exists, so its 5 runs are 5 noise draws (seeds 4242..4246)
  * mean and sample std (ddof=0) over the 5 runs, recorded in results/<group>.json via tools/record.py
Usage: CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/camera_ready/cr_ffhq_pixel_fid.py [--n 5000] [--group cr_ffhq_pixfid] [--dry]
"""
from __future__ import annotations
import argparse, sys, time
from itertools import combinations
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/selection"))
sys.path.insert(0, str(ROOT / "references/base"))
sys.path.insert(0, str(ROOT / "tools"))
from record import record  # noqa: E402
from merge_eval import load_gen, gen_samples, avg_state  # noqa: E402
import realistic_merge_groups as R  # noqa: E402  (_feats, _fid_from_feats: clean-FID in memory)
from ffhq_ae import FFHQConvAE  # noqa: E402

DEV = torch.device("cuda")
S = ROOT / "outputs/selection"
AE = S / "ffhq/ae_d256/current"


@torch.no_grad()
def decode(ae, z, bs=250):
    out = []
    for i in range(0, len(z), bs):
        x = ae.decode(z[i:i + bs].to(DEV).float())
        out.append((x.clamp(0, 1) * 255).byte().cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--group", default="cr_ffhq_pixfid")
    ap.add_argument("--dry", action="store_true", help="do not record")
    a = ap.parse_args(); n = a.n
    t0 = time.time()
    ae = FFHQConvAE(256).to(DEV).eval()
    ae.load_state_dict(torch.load(AE / "ae_decsharp.pt", map_location=DEV, weights_only=False))
    tz = torch.from_numpy(np.load(AE / "test_latents.npy"))
    rf = R._feats(decode(ae, tz[:n]))
    eps = torch.randn(1, n, 256, generator=torch.Generator().manual_seed(4242)).to(DEV)

    def fid_of(samp):
        return R._fid_from_feats(R._feats(decode(ae, samp.reshape(-1, 256).cpu())), rf)

    clrg = [S / f"merge_ffhq_clrg/refdi_ds{i}/ckpt_final.pt" for i in range(5)]
    std = [S / f"merge_ffhq_std/refdi_ds{i}/ckpt_final.pt" for i in range(5)]
    sh = [S / f"ffhq_stdsh/rep{i}/ckpt_final.pt" for i in range(5)]
    for p in clrg + std + sh + [S / "ffhq_distilled/student/ckpt_final.pt"]:
        assert p.exists(), f"MISSING {p}"
    subsets = list(combinations(range(5), 4))
    res = {}

    def merged(paths, idx):
        gs = [load_gen(paths[i], DEV)[0] for i in idx]
        w = gs[0]; w.load_state_dict(avg_state([{k: v.clone() for k, v in g.state_dict().items()} for g in gs]))
        return w

    res["reference"] = []
    for i in range(5):
        g = load_gen(clrg[i], DEV)[0]; g.W.data.zero_()
        res["reference"].append(fid_of(gen_samples(g, eps)))
    res["clrg"] = [fid_of(gen_samples(merged(clrg, idx), eps)) for idx in subsets]
    res["ensemble"] = []
    per = n // 4
    for idx in subsets:
        gs = [load_gen(std[i], DEV)[0] for i in idx]
        mix = torch.cat([gen_samples(g, eps[:, j * per:(j + 1) * per]) for j, g in enumerate(gs)], dim=1)
        res["ensemble"].append(fid_of(mix))
    st = load_gen(S / "ffhq_distilled/student/ckpt_final.pt", DEV)[0]
    res["distilled"] = []
    for sd in range(5):
        e = torch.randn(1, n, 256, generator=torch.Generator().manual_seed(4242 + sd)).to(DEV)
        res["distilled"].append(fid_of(gen_samples(st, e)))
    res["shared_init"] = [fid_of(gen_samples(merged(sh, idx), eps)) for idx in subsets]

    for k, v in res.items():
        v = np.array(v)
        print(f"{k:12s} FID {v.mean():.2f} +- {v.std():.2f}   runs {np.round(v, 2).tolist()}", flush=True)
        if not a.dry:
            record(a.group, k, fid=v.mean(), fid_sd=v.std(), n=n, runs=len(v))
    print(f"n={n} wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
