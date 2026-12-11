"""Table 12: same-class mode heterogeneity."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record as save_result  # noqa: E402
from merge_eval import load_gen, gen_samples, variance_ratio  # noqa
from collect_results import eps_for, AE  # noqa
DEV = torch.device("cuda")


def per_mode_recall(g, eps, tz, ty, tm, M, copy_thr):
    """mean over (class,mode) of: frac of test-mode points within copy_thr of a gen sample."""
    s = gen_samples(g, eps)                     # [nc, n, d]
    recs = np.zeros((eps.shape[0], M))
    for c in range(eps.shape[0]):
        gc = s[c]
        for m in range(M):
            pts = tz[(ty == c) & (tm == m)][:200]
            if len(pts) == 0:
                recs[c, m] = np.nan; continue
            P = torch.from_numpy(pts).float().to(DEV)
            d = torch.cdist(P, gc).min(1).values
            recs[c, m] = float((d < copy_thr).float().mean())
    return recs


def main():
    tz, ty, eps = eps_for(AE["d64"])
    tm = np.load(AE["d64"] / "test_modes.npy"); M = int(tm.max()) + 1
    med = float(torch.cdist(torch.from_numpy(tz[:2000]).float().to(DEV),
                            torch.from_numpy(tz[:2000]).float().to(DEV)).median())
    thr = 0.4 * med
    run = ROOT / "outputs/selection/modesplit"
    clients = [load_gen(run / f"client_{m}" / "ckpt_final.pt", DEV)[0] for m in range(M)]
    pooled = load_gen(run / "pooled" / "ckpt_final.pt", DEV)[0]
    Ws = torch.stack([c.W.data for c in clients])
    work = load_gen(run / "client_0" / "ckpt_final.pt", DEV)[0]

    def report(name, g):
        r = per_mode_recall(g, eps, tz, ty, tm, M, thr)
        cov = np.nanmean(r)                       # mean per-mode recall
        worst = np.nanmean(np.nanmin(r, axis=1))  # worst-mode recall per class, averaged
        v = variance_ratio(gen_samples(g, eps), tz, ty)
        save_result("modesplit", name.strip(), recall=cov, worst=worst, var=v)
        print(f"  {name:28s} mean-mode-recall {cov:.3f}  worst-mode {worst:.3f}  var {v:.2f}")
        return cov, worst

    print(f"Same-class mode heterogeneity: {M} clients, {M} modes/class, copy_thr={thr:.2f}")
    for m in range(M):
        report(f"client {m} (mode {m} only)", clients[m])
    work.W.data.copy_(Ws.mean(0)); report("count-weighted MERGE (1 round)", work)
    report("pooled (all modes, centralized)", pooled)
    print("Pre-reg: if count-weighted worst-mode << pooled worst-mode -> heads collapse modes "
          "(Theorem-0 boundary); if ~= pooled -> CLRG composes same-class heterogeneity.")


if __name__ == "__main__":
    main()
