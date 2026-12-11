"""Table 11: DP-noised reference. Evaluates models trained with --dp-eps."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from collect_results import merge_stats, AE  # noqa: E402

S = ROOT / "outputs/selection"
# epsilon -> list of run dirs, one per independent DP noise draw
ARMS = {
    "inf (non-private)": [S / "merge_clrg64pc_w2048"],
    "8": [S / "dp_eps8.0", S / "dp_eps8.0_ns8", S / "dp_eps8.0_ns9"],
    "1 (strong)": [S / "dp_eps1.0", S / "dp_eps1.0_ns8", S / "dp_eps1.0_ns9"],
}


def main():
    print("DP on the shared reference (d=64, CLRG, k=4)")
    print("mean +/- std over INDEPENDENT DP noise draws (each with its own 4 models);")
    print("the non-private row has no mechanism noise, so its spread is over "
          "bootstrapped 4-model subsets.\n")
    print(f"{'epsilon':>18s} | {'reference EMD':>15s} {'endpoint EMD':>15s} "
          f"{'merged EMD':>15s} {'retention %':>15s} {'var':>13s}")
    for lab, runs in ARMS.items():
        runs = [r for r in runs if r.exists()]
        if not runs:
            print(f"{lab:>18s} |  -- no runs --"); continue
        rows = [merge_stats(r, AE["d64"]) for r in runs]
        agg = lambda key, i=0: (np.mean([r[key][i] if isinstance(r[key], tuple) else r[key]
                                         for r in rows]),
                                np.std([r[key][i] if isinstance(r[key], tuple) else r[key]
                                        for r in rows]))
        # several draws -> spread across draws; one draw -> its own subset spread
        def cell(key, prec=2):
            if len(rows) > 1:
                m, s = agg(key)
                return f"{m:.{prec}f}±{s:.{prec}f}"
            v = rows[0][key]
            return f"{v[0]:.{prec}f}±{v[1]:.{prec}f}" if isinstance(v, tuple) else f"{v:.{prec}f}"
        ref = (f"{agg('ref')[0]:.2f}±{agg('ref')[1]:.2f}" if len(rows) > 1
               else f"{rows[0]['ref']:.2f}")
        record("dp_reference", lab.strip(), ref=agg("ref")[0], end=agg("end")[0], merge=agg("merge")[0], ret=agg("ret")[0], var=agg("var")[0])
        print(f"{lab:>18s} | {ref:>15s} {cell('end'):>15s} {cell('merge'):>15s} "
              f"{cell('ret',1):>15s} {cell('var',3):>13s}   (n_draws={len(rows)})", flush=True)
    print("\nRetention > 100% means the merge beats its own members even when the")
    print("reference it was built on is heavily noised.")


if __name__ == "__main__":
    main()
