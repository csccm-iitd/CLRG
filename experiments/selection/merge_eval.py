"""Shared evaluation utilities: loading, sampling, merging, EMD, variance ratio."""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import ot
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
from mnist.models import MLPGenerator  # noqa: E402
from generators import ResidualMLPGenerator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_gen(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck["args"]
    if a["generator"] == "clrg":
        from merge_mmd_train import CLRG
        nc, dim = ck["model"]["W"].shape[0], ck["model"]["W"].shape[1]
        g = CLRG(num_classes=nc, noise_dim=dim, latent_dim=dim,
                 feat_width=a["feat_width"], feat_seed=a["feat_seed"])
        g.load_state_dict(ck["model"])
        return g.to(device).eval(), a
    dim = ck["model"]["mlp.%d.bias" % (2 * a["num_layers"])].shape[0]
    nc = ck["model"]["class_emb.weight"].shape[0] - 1
    kw = dict(num_classes=nc, noise_dim=dim, latent_dim=dim,
              hidden_dim=a["hidden_dim"], num_layers=a["num_layers"])
    if a["generator"] == "resmlp" and a.get("res_ref") == "bures":
        from merge_mmd_train import BuresResidualMLPGenerator
        g = BuresResidualMLPGenerator(zero_init=False, **kw)
    elif a["generator"] == "resmlp":
        g = ResidualMLPGenerator(zero_init=False, **kw)
    else:
        g = MLPGenerator(**kw)
    g.load_state_dict(ck["model"])
    return g.to(device).eval(), a


def lerp_state(sd1, sd2, alpha):
    return {k: (1 - alpha) * sd1[k] + alpha * sd2[k] for k in sd1}


def avg_state(sds):
    return {k: sum(sd[k] for sd in sds) / len(sds) for k in sds[0]}


@torch.no_grad()
def gen_samples(g, eps, omega=1.0):
    """eps: [nc, n, d] fixed eval noise -> [nc, n, d] outputs."""
    outs = []
    for c in range(eps.shape[0]):
        lbl = torch.full((eps.shape[1],), c, dtype=torch.long, device=eps.device)
        om = torch.full((eps.shape[1],), omega, device=eps.device)
        outs.append(g(eps[c], lbl, om))
    return torch.stack(outs)


def emd_quality(samples, test_z, test_y):
    """mean per-class EMD (exact) between generated and held-out latents."""
    vals = []
    for c in range(samples.shape[0]):
        a = samples[c].cpu().numpy().astype(np.float64)
        b = test_z[test_y == c][:500].astype(np.float64)
        M = ot.dist(a, b)
        vals.append(ot.emd2(np.ones(len(a)) / len(a), np.ones(len(b)) / len(b), M))
    return float(np.mean(vals))


def variance_ratio(samples, test_z, test_y):
    """mean per-class gen-std / real-std; <0.9 flags variance collapse (EMD
    at small n rewards collapse, so this must accompany every EMD number)."""
    s = samples.cpu().numpy()
    rs = [s[c].std(0).mean() / max(test_z[test_y == c][:500].std(0).mean(), 1e-9)
          for c in range(samples.shape[0])]
    return float(np.mean(rs))


@torch.no_grad()
def reference_samples(g, eps):
    """The reference map alone (residual zeroed): the FREE null model that needs
    no training. Bures -> mu + eps A^T; affine -> mu + sigma*eps; mlp -> None."""
    nc = eps.shape[0]
    if hasattr(g, "ref_A"):        # Bures
        return torch.stack([g.ref_mu[c] + eps[c] @ g.ref_A[c].T for c in range(nc)])
    if hasattr(g, "ref_sigma"):    # diagonal affine
        return torch.stack([g.ref_mu[c] + g.ref_sigma[c] * eps[c] for c in range(nc)])
    return None                    # plain mlp: no built-in reference


@torch.no_grad()
def dataset_bures_samples(ae_dir, eps, device):
    """Common null for `mlp` arms: the dataset's per-class Bures reference,
    computable by any client from public moments."""
    from merge_mmd_train import bures_sqrt
    z = np.load(ae_dir / "train_latents.npy"); y = np.load(ae_dir / "train_labels.npy")
    outs = []
    for c in range(eps.shape[0]):
        zc = torch.from_numpy(z[y == c]).float().to(device)
        mu = zc.mean(0); cov = torch.cov(zc.T) + 1e-4 * torch.eye(zc.shape[1], device=device)
        outs.append(mu + eps[c] @ bures_sqrt(cov).T)
    return torch.stack(outs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=ROOT / "outputs/selection/merge_clrg64pc_w2048")
    p.add_argument("--ae-dir", type=Path, default=ROOT /
                   "outputs/mnist/ae_d6")
    p.add_argument("--n-eval", type=int, default=500)
    p.add_argument("--device", default="cuda")
    p.add_argument("--arms", type=str, default="ref,std",
                   help="comma list of arm dir prefixes ({arm}_ds0..3)")
    args = p.parse_args()
    device = torch.device(args.device)

    test_z = np.load(args.ae_dir / "test_latents.npy")
    test_y = np.load(args.ae_dir / "test_labels.npy")
    dim = test_z.shape[1]
    nc = int(test_y.max()) + 1
    epsg = torch.Generator(device="cpu").manual_seed(4242)
    eps = torch.randn(nc, args.n_eval, dim, generator=epsg).to(device)
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]

    for arm in args.arms.split(","):
        gens, sds = [], []
        for ds in range(4):
            g, _ = load_gen(args.run_dir / f"{arm}_ds{ds}" / "ckpt_final.pt", device)
            gens.append(g)
            sds.append({k: v.clone() for k, v in g.state_dict().items()})
        # endpoint quality + map distances
        q_end = [emd_quality(gen_samples(g, eps), test_z, test_y) for g in gens]
        outs = [gen_samples(g, eps) for g in gens]
        scale = float(torch.from_numpy(test_z).std())
        D = [float((outs[i] - outs[j]).pow(2).sum(-1).sqrt().mean()) / scale
             for i, j in itertools.combinations(range(4), 2)]
        print(f"\n=== ARM {arm} ===  endpoint EMD: " +
              " ".join(f"{q:.4f}" for q in q_end) + "   map-D (norm): "
              + " ".join(f"{d:.3f}" for d in D), flush=True)
        # pairwise interpolation barriers
        work = load_gen(args.run_dir / f"{arm}_ds0" / "ckpt_final.pt", device)[0]
        print(f"{'pair':>6s} " + " ".join(f"a={a:<4.2f}" for a in alphas) +
              f" {'B_rel':>7s}")
        brels = []
        for i, j in itertools.combinations(range(4), 2):
            row = []
            for a in alphas:
                work.load_state_dict(lerp_state(sds[i], sds[j], a))
                row.append(emd_quality(gen_samples(work, eps), test_z, test_y))
            ref = max(row[0], row[-1])
            brel = (max(row) - ref) / ref
            brels.append(brel)
            print(f" ({i},{j}) " + " ".join(f"{v:6.4f}" for v in row) +
                  f" {brel:7.3f}", flush=True)
        # k-way average
        work.load_state_dict(avg_state(sds))
        merged = gen_samples(work, eps)
        q_avg = emd_quality(merged, test_z, test_y)
        rel = (q_avg - np.mean(q_end)) / np.mean(q_end)
        # --- reference-alone null, retention, variance ratios ---
        ref_s = reference_samples(gens[0], eps)
        if ref_s is None:  # plain mlp arm -> dataset Bures reference as common null
            ref_s = dataset_bures_samples(args.ae_dir, eps, device)
        q_ref = emd_quality(ref_s, test_z, test_y)
        denom = q_ref - np.mean(q_end)
        retention = (q_ref - q_avg) / denom if abs(denom) > 1e-9 else float("nan")
        vr_end = float(np.mean([variance_ratio(gen_samples(g, eps), test_z, test_y) for g in gens]))
        vr_merged = variance_ratio(merged, test_z, test_y)
        flag = "  <<METRIC-SUSPECT (var<0.9)" if min(vr_end, vr_merged) < 0.9 else ""
        print(f"ARM {arm}: 4-way EMD={q_avg:.4f} ({rel:+.1%} vs endpoint {np.mean(q_end):.4f}) | "
              f"ref-alone={q_ref:.4f}  RETENTION={retention:+.1%} | "
              f"var end={vr_end:.2f} merged={vr_merged:.2f}{flag}")
    print("\nRETENTION = (ref-merged)/(ref-endpoint): 100%=keeps all learning, <=0%=returns reference."
          "\nAny EMD comparison across arms with mismatched var ratios needs FID backup.")


if __name__ == "__main__":
    main()
