"""Table 13A: count-weighted mixture aggregation vs weight averaging."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record as save_result  # noqa: E402
from merge_eval import load_gen, gen_samples, emd_quality, variance_ratio  # noqa
from collect_results import eps_for, AE  # noqa
from modesplit_coverage import mode_centroids, entropy, analyze  # noqa
DEV = torch.device("cuda")


def mixture_samples(gens, weights, eps):
    """Per-class concat of proportional slices from each client (count-weighted mixture)."""
    n = eps.shape[1]
    counts = np.floor(np.asarray(weights) / np.sum(weights) * n).astype(int)
    counts[-1] = n - counts[:-1].sum()
    outs = []
    off = 0
    for g, m in zip(gens, counts):
        s = gen_samples(g, eps[:, off:off + m])   # disjoint eps slices
        outs.append(s); off += m
    return torch.cat(outs, dim=1)                 # [nc, n, d]


class _Fixed:
    """Wrap precomputed samples so analyze()'s gen_samples call returns them."""
    def __init__(self, s): self.s = s


def main():
    tz, ty, eps = eps_for(AE["d64"])
    tm_te = np.load(AE["d64"] / "test_modes.npy")
    tm_tr = np.load(AE["d64"] / "train_modes.npy")
    M = int(tm_te.max()) + 1; nc = int(ty.max()) + 1
    cent = mode_centroids(tz, ty, tm_te, nc, M)
    run = ROOT / "outputs/selection/modesplit"
    clients = [load_gen(run / f"client_{m}" / "ckpt_final.pt", DEV)[0] for m in range(M)]
    pooled = load_gen(run / "pooled" / "ckpt_final.pt", DEV)[0]
    # global mode masses (counts across all classes) as mixture weights
    wts = np.array([(tm_tr == m).sum() for m in range(M)], float)
    print(f"mixture weights (train mode mass): {wts / wts.sum()}")

    # --- achievability: mixture vs pooled vs 1-round average ---
    import merge_eval as ME
    orig = ME.gen_samples
    mix_s = mixture_samples(clients, wts, eps)
    import modesplit_coverage as MC
    MC.gen_samples = lambda g, e: g.s if isinstance(g, _Fixed) else orig(g, e)
    print("\n=== Achievability (Table 12 extension) ===")
    Ws = torch.stack([c.W.data for c in clients])
    work = load_gen(run / "client_0" / "ckpt_final.pt", DEV)[0]
    work.W.data.copy_((Ws * torch.tensor(wts / wts.sum(), device=Ws.device,
                                         dtype=Ws.dtype)[:, None, None, None]).sum(0))
    analyze("count-weighted AVERAGE", work, eps, tz, ty, tm_te, cent, nc, M)
    analyze("count-weighted MIXTURE", _Fixed(mix_s), eps, tz, ty, tm_te, cent, nc, M)
    analyze("pooled (centralized)", pooled, eps, tz, ty, tm_te, cent, nc, M)
    for nm, s in [("MIXTURE", mix_s), ("pooled", orig(pooled, eps)), ("AVERAGE", orig(work, eps))]:
        qe, qv = emd_quality(s, tz, ty), variance_ratio(s, tz, ty); save_result("mixture", nm, emd=qe, var=qv)
        print(f"  {nm:8s} EMD {qe:.2f}  var {qv:.2f}")

    # --- diagnostic: K-metric identity + separation ---
    print("\n=== K-metric diagnostic (Theorem 3b) ===")
    e = torch.randn(4000, eps.shape[2], generator=torch.Generator().manual_seed(7)).to(DEV)
    cvec = lambda c: torch.full((e.shape[0],), c, dtype=torch.long, device=DEV)
    def fdist2(ga, gb):
        with torch.no_grad():
            d2 = 0.0
            for c in range(nc):
                pa = ga.phi(e, cvec(c))                    # [n, w]  (phi shared: frozen)
                dW = ga.W.data[c] - gb.W.data[c]           # [d, w]
                d2 += float(((pa @ dW.T) ** 2).sum(1).mean())
            return d2 / nc
    def kdist2(ga, gb):
        with torch.no_grad():
            d2 = 0.0
            for c in range(nc):
                pa = ga.phi(e, cvec(c))
                K = (pa.T @ pa) / e.shape[0]               # [w, w]
                dW = ga.W.data[c] - gb.W.data[c]           # [d, w]
                d2 += float(torch.einsum("ij,jk,ik->", dW, K, dW))
            return d2 / nc
    # IID null: same width/steps/shard-size, mode labels SHUFFLED within class
    iid = [load_gen(ROOT / f"outputs/selection/modesplit_iidnull/client_{i}/ckpt_final.pt", DEV)[0]
           for i in range(3)]
    id_f, id_k = fdist2(clients[0], clients[1]), kdist2(clients[0], clients[1])
    print(f"identity check (clients 0-1): E||dG||^2 {id_f:.4f}  vs  tr[dW K dW^T] {id_k:.4f}"
          f"  rel-err {abs(id_f - id_k) / id_f:.2e}")
    ms = [np.sqrt(kdist2(clients[i], clients[j])) for i in range(M) for j in range(i + 1, M)]
    ii = [np.sqrt(kdist2(iid[i], iid[j])) for i in range(3) for j in range(i + 1, 3)]
    save_result("mixture", "K", modesplit=np.mean(ms), iid=np.mean(ii))
    print(f"mode-split inter-client K-dist: {np.mean(ms):.3f} ± {np.std(ms):.3f}  {[f'{x:.2f}' for x in ms]}")
    print(f"IID disjoint-shard  K-dist:     {np.mean(ii):.3f} ± {np.std(ii):.3f}  {[f'{x:.2f}' for x in ii]}")
    print(f"separation ratio: {np.mean(ms) / np.mean(ii):.2f}x  "
          f"(pre-reg: >>1 => data-free average-vs-mix decision)")


if __name__ == "__main__":
    main()
