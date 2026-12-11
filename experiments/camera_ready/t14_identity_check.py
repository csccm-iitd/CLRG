"""T14: numerical check of rho_bar = 1 - (sigma_c^2 / sigma^2) * Dbar^2 / 2 (common mean, equal member variance).

Same models, eval noise and rho definition as experiments/selection/theorem0_law.py. For all member pairs (i,j):
  D_ij^2   = E||G_i - G_j||^2 / (d * sigma_c^2)        (per-coordinate, normalised by the target variance, Eq. (1))
  sigma^2  = mean_i V_i,  V_i = mean over dims of the per-dim variance of member i (theorem0_law.var_of)
  sigma_c^2 = mean over dims of the per-dim variance of the pooled held-out test latents
  rho_id   = 1 - (sigma_c^2 / sigma^2) * mean_pairs(D_ij^2) / 2
  rho_ip   = mean_pairs corr_of(i, j)   (inner-product definition; = results/theorem_law.json  <arm>/k4.rho)
Records into the NEW group results/identity_check.json (tools/record.py).
"""
import itertools, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/selection")); sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(ROOT / "tools"))
from record import record  # noqa: E402
from theorem0_law import _flat, var_of, corr_of, FFHQ_AE, CIFAR_AE, DEV  # noqa: E402
from merge_eval import load_gen, gen_samples  # noqa: E402

S = ROOT / "outputs/selection"


@torch.no_grad()
def check(tag, paths, eps, tz):
    outs = [_flat(gen_samples(load_gen(p, DEV)[0], eps)) for p in paths]
    d = outs[0].shape[1]
    sc2 = float(np.var(tz.astype(np.float64), axis=0).mean())
    V = np.array([var_of(o) for o in outs]); s2 = V.mean()
    pairs = list(itertools.combinations(range(len(outs)), 2))
    D2 = np.array([float(((outs[i] - outs[j]) ** 2).sum(1).mean()) / (d * sc2) for i, j in pairs])
    rho_ip = np.mean([corr_of(outs[i], outs[j]) for i, j in pairs])
    # equal-variance / common-mean identity
    rho_id = 1 - (sc2 / s2) * D2.mean() / 2
    # general pairwise identity (own means, own variances): exact up to rounding
    gen = np.mean([(V[i] + V[j] + float(((outs[i].mean(0) - outs[j].mean(0)) ** 2).mean()) - sc2 * D2[n] * 1.0)
                   / (2 * (V[i] * V[j]) ** 0.5) for n, (i, j) in enumerate(pairs)])
    # same identity with member means removed (centred maps, the object rho_bar is defined on)
    co = [o - o.mean(0) for o in outs]
    D2c = np.array([float(((co[i] - co[j]) ** 2).sum(1).mean()) / (d * sc2) for i, j in pairs])
    rho_idc = 1 - (sc2 / s2) * D2c.mean() / 2
    mean_term = float(np.mean([float(((outs[i].mean(0) - outs[j].mean(0)) ** 2).mean()) for i, j in pairs])) / sc2
    rel_spread = float((V.max() - V.min()) / s2)
    print(f"{tag:34s} n={len(outs)} rho_ip {rho_ip:.5f}  rho_identity {rho_id:.5f}  diff {rho_id - rho_ip:+.5f}  "
          f"sigma_c^2 {sc2:.4f} sigma^2 {s2:.4f}  Dbar^2 {D2.mean():.5f}  var spread {rel_spread:.3f}  general {gen:.5f}  centred-D identity {rho_idc:.5f}", flush=True)
    record("identity_check", tag, rho_ip=rho_ip, rho_identity=rho_id, diff=rho_id - rho_ip, sigma_c2=sc2, sigma2=s2,
           Dbar2=D2.mean(), var_rel_spread=rel_spread, rho_general=gen, rho_identity_centred=rho_idc, diff_centred=rho_idc - rho_ip, mean_offset_term=mean_term, n_models=len(outs))


def main():
    tz = np.load(FFHQ_AE / "test_latents.npy")
    eps = torch.randn(1, 1000, tz.shape[1], generator=torch.Generator().manual_seed(4242)).to(DEV)
    for lab, tmpl, rng in [("CLRG (ours)", "merge_ffhq_clrg/refdi_ds{}", 5), ("std MLP independent-init", "merge_ffhq_std/refdi_ds{}", 5)]:
        check(f"FFHQ/{lab}", [S / f"{tmpl.format(i)}/ckpt_final.pt" for i in range(rng)], eps, tz)
    tzc = np.load(CIFAR_AE / "test_latents.npy"); ty = np.load(CIFAR_AE / "test_labels.npy"); nc = int(ty.max()) + 1
    epsc = torch.randn(nc, 500, tzc.shape[1], generator=torch.Generator().manual_seed(4242)).to(DEV)
    for lab, tmpl in [("CLRG (ours)", "merge_clrg64pc_w2048"), ("shared FULL init", "sharedinit_mlp64"),
                      ("std MLP independent-init", "seed_mlp64"), ("trained-hidden Bures", "merge_bures64th")]:
        check(f"CIFAR/{lab}", [S / f"{tmpl}/refdi_ds{i}/ckpt_final.pt" for i in range(8)], epsc, tzc)


if __name__ == "__main__":
    main()
