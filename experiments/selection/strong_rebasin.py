"""Table 2: permutation re-basin (weight matching + activation matching)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import (load_gen, avg_state, gen_samples, emd_quality,  # noqa: E402
                        variance_ratio, dataset_bures_samples)
from rebasin_eval import align_state  # activation matching  # noqa: E402
DEV = torch.device("cuda")


def _lap_max(C):
    r, c = linear_sum_assignment(-C.detach().cpu().numpy())
    p = np.empty(len(c), dtype=np.int64); p[r] = c
    return torch.from_numpy(p).to(C.device)


def weight_match(sdA, sdB, iters=15):
    """Coordinate-descent per-layer permutations aligning B's 3 hidden layers to
    A (maximize <W_l^A, P_l W_l^B P_{l-1}^T> over layers). Returns P1,P2,P3."""
    W1A, W2A, W3A, W4A = sdA["mlp.0.weight"], sdA["mlp.2.weight"], sdA["mlp.4.weight"], sdA["mlp.6.weight"]
    W1B, W2B, W3B, W4B = sdB["mlp.0.weight"], sdB["mlp.2.weight"], sdB["mlp.4.weight"], sdB["mlp.6.weight"]
    n = W1A.shape[0]
    P1 = P2 = P3 = torch.eye(n, device=W1A.device)
    for _ in range(iters):
        C1 = W1A @ W1B.T + W2A.T @ (P2 @ W2B)
        P1 = torch.eye(n, device=W1A.device)[_lap_max(C1)]
        C2 = W2A @ P1 @ W2B.T + W3A.T @ (P3 @ W3B)
        P2 = torch.eye(n, device=W1A.device)[_lap_max(C2)]
        C3 = W3A @ P2 @ W3B.T + W4A.T @ W4B
        P3 = torch.eye(n, device=W1A.device)[_lap_max(C3)]
    return P1.argmax(1), P2.argmax(1), P3.argmax(1)


def apply_hidden_perm(sd, p1, p2, p3):
    sd = {k: v.clone() for k, v in sd.items()}
    sd["mlp.0.weight"] = sd["mlp.0.weight"][p1]; sd["mlp.0.bias"] = sd["mlp.0.bias"][p1]
    sd["mlp.2.weight"] = sd["mlp.2.weight"][p2][:, p1]; sd["mlp.2.bias"] = sd["mlp.2.bias"][p2]
    sd["mlp.4.weight"] = sd["mlp.4.weight"][p3][:, p2]; sd["mlp.4.bias"] = sd["mlp.4.bias"][p3]
    sd["mlp.6.weight"] = sd["mlp.6.weight"][:, p3]
    return sd


def retention(sds, gens, work, eps, test_z, test_y, ref_emd):
    work.load_state_dict(avg_state(sds))
    q = emd_quality(gen_samples(work, eps), test_z, test_y)
    v = variance_ratio(gen_samples(work, eps), test_z, test_y)
    end = np.mean([emd_quality(gen_samples(g, eps), test_z, test_y) for g in gens])
    return q, v, (ref_emd - q) / (ref_emd - end)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--ae-dir", type=Path, required=True)
    p.add_argument("--arm", default="refdi")
    p.add_argument("--k", type=int, default=4, help="models per merge")
    p.add_argument("--groups", type=int, default=8,
                   help="bootstrapped k-subsets -> mean+/-std (1 = a single draw)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    test_z = np.load(args.ae_dir / "test_latents.npy"); test_y = np.load(args.ae_dir / "test_labels.npy")
    nc, dim = int(test_y.max()) + 1, test_z.shape[1]
    eps = torch.randn(nc, 500, dim, generator=torch.Generator().manual_seed(4242)).to(DEV)
    ref_emd = emd_quality(dataset_bures_samples(args.ae_dir, eps, DEV), test_z, test_y)

    paths = sorted((args.run_dir).glob(f"{args.arm}_ds*/ckpt_final.pt"))
    gens = [load_gen(p, DEV)[0] for p in paths]
    sds = [{k: v.clone() for k, v in g.state_dict().items()} for g in gens]
    work = load_gen(paths[0], DEV)[0]
    N, kk = len(gens), min(args.k, len(gens))

    print(f"STRONG RE-BASIN on STANDARD generators ({args.run_dir.name}), N={N} models, "
          f"ref-null EMD={ref_emd:.2f}")
    print(f"mean+/-std over {args.groups} bootstrapped {kk}-model subsets "
          f"(single model EMD is the subset mean).")
    rng = np.random.default_rng(args.seed)
    acc = {m: {"q": [], "v": [], "r": []} for m in ("naive", "activation", "weight")}
    single = []
    for _ in range(args.groups if N > kk else 1):
        idx = rng.choice(N, kk, replace=False) if N > kk else np.arange(N)
        G = [gens[i] for i in idx]; S = [sds[i] for i in idx]
        single.append(np.mean([emd_quality(gen_samples(g, eps), test_z, test_y) for g in G]))
        variants = {
            "naive": S,
            # align every other model onto the first one
            "activation": [S[0]] + [align_state(G[0], G[j], S[j]) for j in range(1, kk)],
            "weight": [S[0]] + [apply_hidden_perm(S[j], *weight_match(S[0], S[j]))
                                for j in range(1, kk)],
        }
        for m, sl in variants.items():
            q, v, r = retention(sl, G, work, eps, test_z, test_y, ref_emd)
            acc[m]["q"].append(q); acc[m]["v"].append(v); acc[m]["r"].append(r)
    ms = lambda a, p=2: f"{np.mean(a):.{p}f}±{np.std(a):.{p}f}"
    for m, lab in [("naive", "naive               "), ("activation", "activation-matching "),
                   ("weight", "weight-matching     ")]:
        d = acc[m]
        record("rebasin", f"{args.run_dir.name}/{m}", emd=np.mean(d["q"]), var=np.mean(d["v"]), ret=np.mean(d["r"]) * 100)
        print(f"  {lab}: EMD={ms(d['q'])}  var={ms(d['v'],3)}  "
              f"retention={np.mean(d['r'])*100:+.0f}%±{np.std(d['r'])*100:.0f}")
    print(f"  single model (context): EMD={ms(single)}")
    print("  (retention << 100% / variance-collapsed => permutation alignment "
          "cannot recover the map ambiguity.)")


if __name__ == "__main__":
    main()
