"""Activation-matching re-basin alignment between two generators."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_eval import load_gen, lerp_state, avg_state, gen_samples, emd_quality  # noqa: E402

DEV = torch.device("cuda")


@torch.no_grad()
def acts(g, eps, cls, om):
    """Activations at every permutable interface."""
    c_emb = g.class_emb(cls)                                   # [n,32]
    oh = torch.nn.functional.silu(g.omega_mlp[0](om.view(-1, 1)))  # [n,32]
    o_emb = g.omega_mlp[2](oh)                                 # [n,32]
    inp = torch.cat([eps, c_emb, o_emb], -1)
    h1 = torch.relu(g.mlp[0](inp))
    h2 = torch.relu(g.mlp[2](h1))
    h3 = torch.relu(g.mlp[4](h2))
    return dict(c=c_emb, oh=oh, o=o_emb, h1=h1, h2=h2, h3=h3)


def match(a, b):
    """Permutation p maximizing correlation: b[:, p] aligns to a."""
    a = a - a.mean(0); b = b - b.mean(0)
    C = (a.T @ b).cpu().numpy()
    ri, ci = linear_sum_assignment(-C)
    p = np.empty(len(ci), dtype=np.int64)
    p[ri] = ci
    return torch.from_numpy(p)


def align_state(gA, gB, sdB):
    """Return sdB with units permuted to align with gA (function unchanged)."""
    n = 4096
    nd, nc = gA.noise_dim, gA.num_classes
    gen = torch.Generator().manual_seed(99)
    eps = torch.randn(n, nd, generator=gen).to(DEV)
    cls = torch.randint(0, nc, (n,), generator=gen).to(DEV)
    om = torch.full((n,), 1.0, device=DEV)
    aA, aB = acts(gA, eps, cls, om), acts(gB, eps, cls, om)
    P = {k: match(aA[k], aB[k]).to(DEV) for k in aA}
    sd = {k: v.clone() for k, v in sdB.items()}
    # class-emb dims: emb cols + mlp.0 input cols [nd:nd+32]
    sd["class_emb.weight"] = sd["class_emb.weight"][:, P["c"]]
    # omega hidden: omega_mlp.0 rows, omega_mlp.2 cols
    sd["omega_mlp.0.weight"] = sd["omega_mlp.0.weight"][P["oh"]]
    sd["omega_mlp.0.bias"] = sd["omega_mlp.0.bias"][P["oh"]]
    sd["omega_mlp.2.weight"] = sd["omega_mlp.2.weight"][:, P["oh"]]
    # omega out: omega_mlp.2 rows, mlp.0 input cols [nd+32:nd+64]
    sd["omega_mlp.2.weight"] = sd["omega_mlp.2.weight"][P["o"]]
    sd["omega_mlp.2.bias"] = sd["omega_mlp.2.bias"][P["o"]]
    cols = torch.cat([torch.arange(nd, device=DEV), nd + P["c"], nd + 32 + P["o"]])
    sd["mlp.0.weight"] = sd["mlp.0.weight"][:, cols]
    # hidden layers
    for key, win, wout in [("h1", "mlp.0", "mlp.2"), ("h2", "mlp.2", "mlp.4"),
                           ("h3", "mlp.4", "mlp.6")]:
        p = P[key]
        sd[f"{win}.weight"] = sd[f"{win}.weight"][p]
        sd[f"{win}.bias"] = sd[f"{win}.bias"][p]
        sd[f"{wout}.weight"] = sd[f"{wout}.weight"][:, p]
    return sd


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=ROOT / "outputs/selection/merge_clrg64pc_w2048")
    p.add_argument("--ae-dir", type=Path, default=ROOT /
                   "outputs/mnist/ae_d6")
    args = p.parse_args()
    run_dir, ae = args.run_dir, args.ae_dir
    test_z, test_y = np.load(ae / "test_latents.npy"), np.load(ae / "test_labels.npy")
    dim, nc = test_z.shape[1], int(test_y.max()) + 1
    epsg = torch.Generator().manual_seed(4242)
    eps = torch.randn(nc, 500, dim, generator=epsg).to(DEV)

    for arm in ["refdi", "stddi"]:
        gens, sds = [], []
        for ds in range(4):
            g, _ = load_gen(run_dir / f"{arm}_ds{ds}" / "ckpt_final.pt", DEV)
            gens.append(g)
            sds.append({k: v.clone() for k, v in g.state_dict().items()})
        work = load_gen(run_dir / f"{arm}_ds0" / "ckpt_final.pt", DEV)[0]
        print(f"\n=== ARM {arm} (aligned to model 0's basis) ===")
        print(f"{'pair':>6s} {'end_i':>7s} {'end_j':>7s} {'mid_vanilla':>11s} {'mid_aligned':>11s}")
        aligned_sds = [sds[0]] + [align_state(gens[0], gens[j], sds[j]) for j in range(1, 4)]
        # sanity: alignment must not change the function
        work.load_state_dict(aligned_sds[1])
        f_chg = emd_quality(gen_samples(work, eps), test_z, test_y)
        for i, j in itertools.combinations(range(4), 2):
            def emd_at(sd):
                work.load_state_dict(sd)
                return emd_quality(gen_samples(work, eps), test_z, test_y)
            ei, ej = emd_at(sds[i]), emd_at(sds[j])
            mv = emd_at(lerp_state(sds[i], sds[j], 0.5))
            ma = emd_at(lerp_state(aligned_sds[i], aligned_sds[j], 0.5))
            print(f" ({i},{j}) {ei:7.3f} {ej:7.3f} {mv:11.3f} {ma:11.3f}", flush=True)
        work.load_state_dict(avg_state(aligned_sds))
        q = emd_quality(gen_samples(work, eps), test_z, test_y)
        print(f"model-1 EMD after alignment (sanity, should equal endpoint): {f_chg:.3f}")
        print(f"ALIGNED 4-way average EMD: {q:.3f}")
    print("\nPrediction: refdi aligned midpoints ~ endpoints; stddi aligned midpoints stay bad.")


if __name__ == "__main__":
    main()
