"""Layer-wise partial merging of standard MLP generators.

For k independently trained (or shared-init) MLPs, average only a subset of
layers and keep the rest from an anchor client. Reports EMD, variance ratio
and the per-layer hidden-feature energy E||h_l||^2 of the partially merged net,
averaged over anchors and bootstrapped k-subsets. CLRG (full merge) is the
reference row.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import load_gen, gen_samples, emd_quality, variance_ratio, avg_state  # noqa
DEV = torch.device("cuda")


def groups(sd, num_layers):
    """Layer groups: 'in' = class/omega embeddings + first linear, 'h1'.. hidden, 'out'."""
    g = {"emb": [k for k in sd if k.startswith(("class_emb", "omega_mlp"))]}
    lin = [2 * i for i in range(num_layers + 1)]
    for j, li in enumerate(lin):
        name = "in" if j == 0 else ("out" if j == num_layers else f"h{j}")
        g[name] = [f"mlp.{li}.weight", f"mlp.{li}.bias"]
    return g


@torch.no_grad()
def feat_energy(g, eps):
    """mean E||h||^2 / width after each hidden ReLU, over classes."""
    acts = []
    hooks = [m.register_forward_hook(lambda m, i, o: acts.append(o.pow(2).mean().item()))
             for m in g.mlp if isinstance(m, torch.nn.ReLU)]
    gen_samples(g, eps)
    for h in hooks:
        h.remove()
    a = np.array(acts).reshape(eps.shape[0], -1)
    return a.mean(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--ae-dir", required=True)
    p.add_argument("--arm", default="refdi")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--boot", type=int, default=10)
    a = p.parse_args()
    ae = Path(a.ae_dir)
    tz = np.load(ae / "test_latents.npy"); ty = np.load(ae / "test_labels.npy")
    nc, d = int(ty.max()) + 1, tz.shape[1]
    eps = torch.randn(nc, 500, d, generator=torch.Generator().manual_seed(4242)).to(DEV)
    paths = sorted(Path(a.run_dir).glob(f"{a.arm}_ds*/ckpt_final.pt"))
    gens, args = zip(*[load_gen(q, DEV) for q in paths])
    L = args[0]["num_layers"]
    sds = [{kk: v.clone() for kk, v in g.state_dict().items()} for g in gens]
    G = groups(sds[0], L)
    order = ["emb", "in"] + [f"h{j}" for j in range(1, L)] + ["out"]
    # subsets to average: none, each single group, prefixes (early), suffixes (late), all
    cfgs = {"none (anchor)": []}
    for gname in order:
        cfgs[f"only {gname}"] = [gname]
    for j in range(2, len(order)):
        cfgs[f"early {'+'.join(order[:j])}"] = order[:j]
    for j in range(1, len(order) - 1):
        cfgs[f"late {'+'.join(order[-j:])}"] = order[-j:]
    cfgs["all (full merge)"] = order
    work = load_gen(paths[0], DEV)[0]
    end = np.array([emd_quality(gen_samples(g, eps), tz, ty) for g in gens])
    print(f"run {a.run_dir}  N={len(gens)} k={a.k}  endpoint EMD {end.mean():.2f}±{end.std():.2f}")
    print(f"{'averaged layers':34s} {'EMD':>13s} {'var':>12s}  feat energy per hidden layer")
    rng = np.random.default_rng(0)
    subsets = [rng.choice(len(gens), a.k, replace=False) for _ in range(a.boot)]
    for name, gl in cfgs.items():
        keys = [k for gg in gl for k in G[gg]]
        q, v, fe = [], [], []
        for idx in subsets:
            avg = avg_state([sds[i] for i in idx])
            for anchor in idx[:2]:
                sd = {kk: (avg[kk] if kk in keys else sds[anchor][kk]) for kk in sds[0]}
                work.load_state_dict(sd)
                s = gen_samples(work, eps)
                q.append(emd_quality(s, tz, ty)); v.append(variance_ratio(s, tz, ty))
                fe.append(feat_energy(work, eps))
                if not keys:
                    break
        fe = np.mean(fe, 0)
        record("partial_merge", f"{Path(a.run_dir).name}/{name}", emd=np.mean(q), var=np.mean(v))
        print(f"{name:34s} {np.mean(q):6.2f}±{np.std(q):5.2f} {np.mean(v):6.3f}±{np.std(v):.3f}  "
              + " ".join(f"{x:.3f}" for x in fe), flush=True)


if __name__ == "__main__":
    main()
